//! How Qwen3.5 and later models read pictures.

use std::ops::Range;

use nn::{DType, Linear, Tensor, add, embedding, gelu, mul};

use crate::{
    Error, Result,
    config::Norm,
    decoder::{AnyNorm, Vision},
    image::{Cut, Filter, Fit, MarkNames, Patches},
    layers::{Between, EncoderLayer, PatchInput, PatchPositions, Plain},
    models::{Opened, PictureSettings, Pictures},
    weights::{PictureNames, Weights},
};

pub(in crate::models) const PICTURES: Pictures = Pictures {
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
            ("ffn_up", "mlp.linear_fc1"),
            ("ffn_down", "mlp.linear_fc2"),
            ("ln1", "norm1"),
            ("ln2", "norm2"),
        ],
        outside: &[
            ("v.patch_embd.weight.1", SECOND),
            ("v.patch_embd", "model.visual.patch_embed.proj"),
            ("v.position_embd", "model.visual.pos_embed"),
            ("v.post_ln", "model.visual.merger.norm"),
            ("mm.0", "model.visual.merger.linear_fc1"),
            ("mm.2", "model.visual.merger.linear_fc2"),
        ],
        is_turned: false,
    },
    open: |settings, weights| Encoder::open(settings, weights),
};

/// The weights for the second frame of a video, which only GGUF files have on their own
pub(in crate::models) const SECOND: &str = "model.visual.patch_embed.proj.weight.1";

const NORM: Norm = Norm::layer(1e-6);

struct Encoder {
    input: PatchInput,
    /// Learned vectors for a square of places. Pictures are stretched over it.
    places: Tensor,
    side: usize,
    frequencies: Tensor,
    layers: Vec<EncoderLayer>,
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
            is_spatial: true,
            sees_ahead: false,
            filter: Filter::Cubic,
        };
        let base = settings.rope_base(10_000.0)?;
        let vision = &mut settings.vision;
        let (hidden, heads) = (vision.size("hidden_size")?, vision.size("num_heads")?);
        let (inner, layers) = (vision.size("intermediate_size")?, vision.size("depth")?);
        let places = vision.size("num_position_embeddings")?;
        let out = vision.size("out_hidden_size")?;
        vision.only("patch_size", cut.patch)?;
        vision.only("spatial_merge_size", cut.group)?;
        vision.only("temporal_patch_size", 2)?;
        vision.only("hidden_act", "gelu_pytorch_tanh")?;
        let more: Option<Vec<usize>> = vision.optional("deepstack_visual_indexes")?;
        if more.is_some_and(|layers| !layers.is_empty()) {
            let message = "`deepstack_visual_indexes` is not supported";
            return Err(Error::Config(message.into()));
        }
        let side = places.isqrt();
        if hidden % heads != 0 || (hidden / heads) % 4 != 0 || side * side != places {
            let message = "the sizes in `vision_config` do not fit together";
            return Err(Error::Config(message.into()));
        }

        let name = |part: &str| format!("model.visual.{part}");
        let layer = |index: usize| {
            let name = |part: &str| name(&format!("blocks.{index}.{part}"));
            let linear = |part, out, r#in| weights.linear(&name(part), out, r#in, true);
            Ok(EncoderLayer {
                heads,
                key_heads: heads,
                input: EncoderLayer::input(weights, &[name("attn.qkv")], hidden, true)?,
                output: linear("attn.proj", hidden, hidden)?,
                norms: [
                    weights.norm(&name("norm1"), hidden, NORM)?,
                    weights.norm(&name("norm2"), hidden, NORM)?,
                ],
                feed_forward: Box::new(Plain::new(
                    linear("mlp.linear_fc1", inner, hidden)?,
                    linear("mlp.linear_fc2", hidden, inner)?,
                    Between::GeluTanh,
                )),
            })
        };
        let size = hidden * cut.group * cut.group;
        let join = |part, out| weights.linear(&name(part), out, size, true);
        let colors = [
            settings.colors("image_mean")?,
            settings.colors("image_std")?,
        ];
        let bias = weights.tensor_as(&name("patch_embed.proj.bias"), &[hidden], DType::F32)?;
        // A quarter of each head: the same speeds for the rows and for the columns
        let count = hidden / heads / 4;
        let speed = |pair: usize| base.powf(-(pair as f32) / count as f32);
        let speeds: Vec<_> = (0..count).map(speed).collect();
        let encoder = Self {
            input: PatchInput::new(
                colors,
                patch_weight(weights, hidden, cut.patch)?,
                Some(bias),
            )?,
            places: weights.tensor_as(&name("pos_embed.weight"), &[places, hidden], DType::F32)?,
            side,
            frequencies: PatchPositions::frequencies([speeds.clone(), speeds], weights.device())?,
            layers: (0..layers).map(layer).collect::<Result<_>>()?,
            norm: weights.norm(&name("merger.norm"), hidden, NORM)?,
            join: [
                join("merger.linear_fc1", size)?,
                join("merger.linear_fc2", out)?,
            ],
            dtype: weights.dtype(),
        };
        if out != settings.hidden {
            let message = "`out_hidden_size` in `vision_config` is not the size of the decoder";
            return Err(Error::Config(message.into()));
        }
        Ok((cut, Box::new(encoder)))
    }

    /// The learned vectors are for a picture of a fixed size. For each patch, this gives the four
    /// closest places in it, and the share of each.
    fn closest(&self, patches: &Patches) -> [(Vec<i32>, Vec<f32>); 4] {
        let last = (self.side - 1) as f32;
        let along = |at: usize, count: usize| {
            let at = at as f32 * last / (count.max(2) - 1) as f32;
            let low = at.floor();
            [(low, 1.0 - (at - low)), ((low + 1.0).min(last), at - low)]
        };
        [(0, 0), (0, 1), (1, 0), (1, 1)].map(|(down, right)| {
            let (mut places, mut shares) = (Vec::new(), Vec::new());
            for [row, column] in patches.places() {
                let (row, share) = along(row, patches.rows)[down];
                let (column, other) = along(column, patches.columns)[right];
                places.push(row as i32 * self.side as i32 + column as i32);
                shares.push(share * other);
            }
            (places, shares)
        })
    }

    /// The learned vectors of some patches
    fn learned(
        &self,
        closest: &[(Vec<i32>, Vec<f32>); 4],
        rows: Range<usize>,
    ) -> nn::Result<Tensor> {
        let device = self.places.device();
        let mut sum: Option<Tensor> = None;
        for (places, shares) in closest {
            let places = Tensor::from_slice(&places[rows.clone()], [rows.len()], device)?;
            let shares = Tensor::from_slice(&shares[rows.clone()], [rows.len(), 1], device)?;
            let part = mul(&embedding(&places, &self.places)?, &shares)?;
            sum = Some(match sum {
                Some(sum) => add(&sum, &part)?,
                None => part,
            });
        }
        sum.ok_or_else(|| nn::Error::Shape("there are no patches".into()))
    }
}

/// The two frames of a video in a patch are the same for a picture, so their weights add up.
pub(in crate::models) fn patch_weight(
    weights: &Weights,
    hidden: usize,
    patch: usize,
) -> Result<Tensor> {
    let name = "model.visual.patch_embed.proj.weight";
    let values = 3 * patch * patch;
    let read = |name, shape: &[usize]| weights.tensor_as(name, shape, DType::F32);
    let (first, second) = if weights.is_gguf() {
        let shape = [hidden, 3, patch, patch];
        (read(name, &shape)?, read(SECOND, &shape)?)
    } else {
        let both = read(name, &[hidden, 3, 2, patch, patch])?;
        let both = both.reshape([hidden, 3, 2, patch * patch])?;
        let copy = |frame| -> Result<_> {
            let part = Tensor::zeros([hidden, 3, 1, patch * patch], both.dtype(), both.device())?;
            part.copy_from(&both.slice(2, frame..frame + 1)?)?;
            Ok(part)
        };
        (copy(0)?, copy(1)?)
    };
    let shape = [hidden, values];
    Ok(add(&first.reshape(shape)?, &second.reshape(shape)?)?)
}

impl Vision for Encoder {
    fn forward(&self, patches: &Patches) -> nn::Result<Tensor> {
        let closest = self.closest(patches);
        let mut x = self.input.forward_with(patches, |rows, x| {
            add(&x, &self.learned(&closest, rows)?)?.cast(self.dtype)
        })?;
        let places = PatchPositions::new(patches, &self.frequencies)?;
        for layer in &self.layers {
            x = layer.forward(&x, Some(&places))?;
        }
        let x = self.norm.forward(&x)?;
        let size = x.shape()[1] * patches.group * patches.group;
        let x = x.reshape([x.len() / size, size])?;
        self.join[1].forward(&gelu(&self.join[0].forward(&x)?)?)
    }
}
