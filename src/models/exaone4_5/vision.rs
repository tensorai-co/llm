//! How EXAONE 4.5 reads pictures. In most layers, patches see only those close to them.

use std::collections::BTreeMap;

use nn::{DType, Linear, Tensor, embedding, gelu};

use crate::{
    Error, Result,
    config::Norm,
    decoder::{AnyNorm, Vision},
    image::{Cut, Filter, Fit, MarkNames, Patches},
    layers::{EncoderLayer, Gated, PatchInput, PatchPositions, Windows},
    models::{
        Opened, PictureSettings, Pictures,
        qwen3_5::vision::{SECOND, patch_weight},
    },
    weights::{PictureNames, Weights},
};

pub(super) const PICTURES: Pictures = Pictures {
    marks: MarkNames {
        text: None,
        group: "<|image_pad|>",
        start: None,
        line: None,
        end: None,
    },
    starts: &["model.visual."],
    gguf: PictureNames {
        layers: "model.visual.blocks",
        parts: &[
            ("attn_qkv", "attn.qkv"),
            ("attn_out", "attn.proj"),
            ("ffn_gate", "mlp.gate_proj"),
            ("ffn_up", "mlp.up_proj"),
            ("ffn_down", "mlp.down_proj"),
            ("ln1", "norm1"),
            ("ln2", "norm2"),
        ],
        outside: &[
            ("v.patch_embd.weight.1", SECOND),
            ("v.patch_embd", "model.visual.patch_embed.proj"),
            ("v.post_ln", "model.visual.merger.ln_q"),
            ("mm.0", "model.visual.merger.mlp.0"),
            ("mm.2", "model.visual.merger.mlp.2"),
        ],
        is_turned: false,
    },
    open: |settings, weights| Encoder::open(settings, weights),
};

const NORM: Norm = Norm::rms(1e-6);

struct Encoder {
    input: PatchInput,
    frequencies: Tensor,
    /// Each layer, and whether all patches see each other in it
    layers: Vec<(EncoderLayer, bool)>,
    /// Groups on each side of a window
    window: usize,
    norm: AnyNorm,
    /// From each group of patches to one vector
    join: [Linear; 2],
    dtype: DType,
}

impl Encoder {
    fn open(mut settings: PictureSettings, weights: &Weights) -> Result<Opened> {
        let cut = Cut {
            patch: settings.number("patch_size")?,
            group: settings.number("merge_size")?,
            fit: Fit::Pixels {
                least: settings.limit("shortest_edge")?,
                most: settings.limit("longest_edge")?,
            },
            filter: Filter::Cubic,
            is_spatial: false,
            sees_ahead: false,
        };
        let base = settings.rope_base(10_000.0)?;
        let vision = &mut settings.vision;
        let (hidden, heads) = (vision.size("hidden_size")?, vision.size("num_heads")?);
        let key_heads = vision.size("num_key_value_heads")?;
        let (inner, layers) = (vision.size("intermediate_size")?, vision.size("depth")?);
        let out = vision.size("out_hidden_size")?;
        let window = vision.size("window_size")? / cut.patch / cut.group;
        let full: Vec<usize> = vision.required("fullatt_block_indexes")?;
        vision.only("patch_size", cut.patch)?;
        vision.only("spatial_merge_size", cut.group)?;
        vision.only("temporal_patch_size", 2)?;
        vision.only("hidden_act", "silu")?;
        let fits = hidden % heads == 0 && (hidden / heads) % 4 == 0 && heads % key_heads == 0;
        if !fits || window == 0 || out != settings.hidden {
            let message = "the sizes in `vision_config` do not fit together";
            return Err(Error::Config(message.into()));
        }

        let name = |part: &str| format!("model.visual.{part}");
        let layer = |index: usize| -> Result<_> {
            let name = |part: &str| name(&format!("blocks.{index}.{part}"));
            let values = hidden + 2 * key_heads * (hidden / heads);
            let layer = EncoderLayer {
                heads,
                key_heads,
                input: weights.linear(&name("attn.qkv"), values, hidden, true)?,
                output: weights.linear(&name("attn.proj"), hidden, hidden, true)?,
                norms: [
                    weights.norm(&name("norm1"), hidden, NORM)?,
                    weights.norm(&name("norm2"), hidden, NORM)?,
                ],
                feed_forward: Box::new(Gated::open_with(
                    weights,
                    &name("mlp"),
                    [hidden, inner],
                    true,
                )?),
            };
            Ok((layer, full.contains(&index)))
        };
        let size = hidden * cut.group * cut.group;
        let join = |part, out| weights.linear(&name(part), out, size, true);
        let colors = [
            settings.colors("image_mean")?,
            settings.colors("image_std")?,
        ];
        // A quarter of each head: the same speeds for the rows and for the columns
        let count = hidden / heads / 4;
        let speed = |pair: usize| base.powf(-(pair as f32) / count as f32);
        let speeds: Vec<_> = (0..count).map(speed).collect();
        let encoder = Self {
            input: PatchInput::new(colors, patch_weight(weights, hidden, cut.patch)?, None)?,
            frequencies: PatchPositions::frequencies([speeds.clone(), speeds], weights.device())?,
            layers: (0..layers).map(layer).collect::<Result<_>>()?,
            window,
            norm: weights.norm(&name("merger.ln_q"), hidden, NORM)?,
            join: [join("merger.mlp.0", size)?, join("merger.mlp.2", out)?],
            dtype: weights.dtype(),
        };
        Ok((cut, Box::new(encoder)))
    }

    /// An order of the patches where each window is in one piece, after others of its shape.
    fn windows(&self, patches: &Patches) -> nn::Result<(Vec<usize>, Vec<Windows>)> {
        let side = self.window * patches.group;
        let places: Vec<_> = patches.places().collect();
        let mut windows: BTreeMap<[usize; 2], Vec<usize>> = BTreeMap::new();
        for (patch, place) in places.iter().enumerate() {
            let window = place.map(|at| at / side);
            windows.entry(window).or_default().push(patch);
        }
        let mut shapes: BTreeMap<[usize; 2], Vec<Vec<usize>>> = BTreeMap::new();
        for ([row, column], inside) in windows {
            let shape = [
                side.min(patches.rows - row * side),
                side.min(patches.columns - column * side),
            ];
            shapes.entry(shape).or_default().push(inside);
        }
        let (mut order, mut all) = (Vec::new(), Vec::new());
        for windows in shapes.into_values() {
            // Only the distance between patches matters, so all of them can start at 0.
            let inside = windows[0].iter().map(|&at| places[at].map(|at| at % side));
            let inside: Vec<_> = inside.collect();
            let start = order.len();
            let count = windows.len();
            order.extend(windows.into_iter().flatten());
            all.push(Windows {
                patches: start..order.len(),
                count,
                places: PatchPositions::of(&inside, &self.frequencies)?,
            });
        }
        Ok((order, all))
    }
}

impl Vision for Encoder {
    fn forward(&self, patches: &Patches) -> nn::Result<Tensor> {
        let (order, windows) = self.windows(patches)?;
        let pick = |x: &Tensor, rows: &[usize]| {
            let rows: Vec<_> = rows.iter().map(|&row| row as i32).collect();
            embedding(&Tensor::from_slice(&rows, [rows.len()], x.device())?, x)
        };
        let places: Vec<_> = patches.places().collect();
        let places: Vec<_> = order.iter().map(|&patch| places[patch]).collect();
        let places = PatchPositions::of(&places, &self.frequencies)?;
        let x = self.input.forward(patches)?.cast(self.dtype)?;
        let mut x = pick(&x, &order)?;
        for (layer, sees_all) in &self.layers {
            x = if *sees_all {
                layer.forward(&x, Some(&places))?
            } else {
                layer.forward_in(&x, &windows)?
            };
        }
        let x = self.norm.forward(&x)?;
        let each = patches.group * patches.group;
        let size = x.shape()[1] * each;
        let x = x.reshape([x.len() / size, size])?;
        let x = self.join[1].forward(&gelu(&self.join[0].forward(&x)?)?)?;
        // Back to the order of the picture
        let mut back = vec![0; x.shape()[0]];
        for (now, patches) in order.chunks(each).enumerate() {
            back[patches[0] / each] = now;
        }
        pick(&x, &back)
    }
}
