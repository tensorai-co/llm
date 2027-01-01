//! How Mistral Small 3.1 and later, Ministral 3 and Devstral 2 read pictures.

use nn::{DType, Linear, RmsNorm, Tensor, gelu};

use crate::{
    Error, Result,
    config::Norm,
    decoder::{AnyNorm, Vision},
    image::{Cut, Filter, Fit, MarkNames, Patches},
    layers::{EncoderLayer, Gated, PatchInput, PatchPositions},
    models::{Opened, PictureSettings, Pictures},
    weights::{PictureNames, Weights},
};

pub(in crate::models) const PICTURES: Pictures = Pictures {
    marks: MarkNames {
        text: None,
        group: "[IMG]",
        start: None,
        line: Some("[IMG_BREAK]"),
        end: Some("[IMG_END]"),
    },
    starts: &["vision_tower.", "multi_modal_projector."],
    gguf: PictureNames {
        layers: "vision_tower.transformer.layers",
        parts: &[
            ("attn_q", "attention.q_proj"),
            ("attn_k", "attention.k_proj"),
            ("attn_v", "attention.v_proj"),
            ("attn_out", "attention.o_proj"),
            ("ffn_gate", "feed_forward.gate_proj"),
            ("ffn_up", "feed_forward.up_proj"),
            ("ffn_down", "feed_forward.down_proj"),
            ("ln1", "attention_norm"),
            ("ln2", "ffn_norm"),
        ],
        outside: &[
            ("v.patch_embd", "vision_tower.patch_conv"),
            ("v.pre_ln", "vision_tower.ln_pre"),
            ("mm.input_norm", "multi_modal_projector.norm"),
            (
                "mm.patch_merger",
                "multi_modal_projector.patch_merger.merging_layer",
            ),
            ("mm.1", "multi_modal_projector.linear_1"),
            ("mm.2", "multi_modal_projector.linear_2"),
        ],
        is_turned: true,
    },
    open: |settings, weights| Encoder::open(settings, weights),
};

const EPS: f32 = 1e-5;

struct Encoder {
    input: PatchInput,
    input_norm: RmsNorm,
    frequencies: Tensor,
    layers: Vec<EncoderLayer>,
    norm: RmsNorm,
    /// From each group of patches to one
    join: Linear,
    output: [Linear; 2],
    dtype: DType,
}

impl Encoder {
    fn open(mut settings: PictureSettings, weights: &Weights) -> Result<Opened> {
        let vision = &mut settings.vision;
        let (hidden, heads) = (
            vision.size("hidden_size")?,
            vision.size("num_attention_heads")?,
        );
        let inner = vision.size("intermediate_size")?;
        let layers = vision.size("num_hidden_layers")?;
        let patch = vision.size("patch_size")?;
        let base = settings.rope_base(10_000.0)?;
        let vision = &mut settings.vision;
        vision.only("hidden_act", "silu")?;
        vision.only("num_channels", 3)?;
        if hidden % heads != 0 || (hidden / heads) % 4 != 0 {
            let message = "the sizes in `vision_config` do not fit together";
            return Err(Error::Config(message.into()));
        }
        let cut = Cut {
            patch,
            group: settings.group.unwrap_or(2),
            fit: Fit::Side(settings.limit("longest_edge")?),
            is_spatial: false,
            sees_ahead: false,
            filter: Filter::Cubic,
        };

        // GGUF files have their own img_break vector, which is also in the decoder.
        weights.ignore("v.token_embd.img_break");
        let norm = |name: &str, eps| weights.rms_norm(name, hidden, Norm::rms(eps));
        let layer = |index: usize| {
            let name = |part: &str| format!("vision_tower.transformer.layers.{index}.{part}");
            for part in ["attention.q_proj", "attention.k_proj"] {
                weights.turn_heads(&name(part), heads, hidden / heads);
            }
            let input = ["q", "k", "v"].map(|part| name(&format!("attention.{part}_proj")));
            Ok(EncoderLayer {
                heads,
                key_heads: heads,
                input: EncoderLayer::input(weights, &input, hidden, false)?,
                output: weights.linear(&name("attention.o_proj"), hidden, hidden, false)?,
                norms: [
                    AnyNorm::Rms(norm(&name("attention_norm"), EPS)?),
                    AnyNorm::Rms(norm(&name("ffn_norm"), EPS)?),
                ],
                feed_forward: Box::new(Gated::open(weights, &name("feed_forward"), hidden, inner)?),
            })
        };
        let shape = [hidden, 3, patch, patch];
        let weight = weights.tensor_as("vision_tower.patch_conv.weight", &shape, DType::F32)?;
        let weight = weight.reshape([hidden, 3 * patch * patch])?;
        let colors = [
            settings.colors("image_mean")?,
            settings.colors("image_std")?,
        ];
        // Rows and columns take turns.
        let count = hidden / heads / 4;
        let speeds = |first: usize| {
            let speed = |pair: usize| (first + 2 * pair) as f32 / (2 * count) as f32;
            let speeds = (0..count).map(|pair| f32::powf(base, -speed(pair)));
            speeds.collect::<Vec<_>>()
        };
        let part = |part: &str| format!("multi_modal_projector.{part}");
        let output = |name, r#in| weights.linear(&part(name), settings.hidden, r#in, false);
        let encoder = Self {
            input: PatchInput::new(colors, weight, None)?,
            input_norm: norm("vision_tower.ln_pre", EPS)?,
            frequencies: PatchPositions::frequencies([speeds(0), speeds(1)], weights.device())?,
            layers: (0..layers).map(layer).collect::<Result<_>>()?,
            norm: norm(&part("norm"), settings.eps)?,
            join: weights.linear(
                &part("patch_merger.merging_layer"),
                hidden,
                hidden * cut.group * cut.group,
                false,
            )?,
            output: [
                output("linear_1", hidden)?,
                output("linear_2", settings.hidden)?,
            ],
            dtype: weights.dtype(),
        };
        Ok((cut, Box::new(encoder)))
    }
}

impl Vision for Encoder {
    fn forward(&self, patches: &Patches) -> nn::Result<Tensor> {
        let x = self.input.forward(patches)?;
        let x = x.cast(self.dtype)?;
        let mut x = self.input_norm.forward(&x)?;
        let places = PatchPositions::new(patches, &self.frequencies)?;
        for layer in &self.layers {
            x = layer.forward(&x, Some(&places))?;
        }
        // The first values of all patches in a group come first, then the second ones.
        let x = self.norm.forward(&x)?;
        let (hidden, group) = (x.shape()[1], patches.group * patches.group);
        let groups = patches.count() / group;
        let turned = Tensor::zeros([groups, hidden, group], x.dtype(), x.device())?;
        turned.copy_from(&x.reshape([groups, group, hidden])?.transpose(1, 2)?)?;
        let x = self
            .join
            .forward(&turned.reshape([groups, hidden * group])?)?;
        self.output[1].forward(&gelu(&self.output[0].forward(&x)?)?)
    }
}
