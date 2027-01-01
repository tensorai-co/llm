//! How Gemma 3 reads pictures.

use nn::{DType, Linear, RmsNorm, Tensor, add, embedding, mean};

use crate::{
    Error, Result,
    config::Norm,
    decoder::{AnyNorm, Vision},
    image::{Cut, Filter, Fit, MarkNames, Patches},
    layers::{Between, EncoderLayer, PatchInput, Plain},
    models::{Opened, PictureSettings, Pictures},
    weights::{PictureNames, Weights},
};

pub(super) const PICTURES: Pictures = Pictures {
    marks: MarkNames {
        text: Some((
            "<start_of_image>",
            "\n\n<start_of_image><image_soft_token><end_of_image>\n\n",
        )),
        group: "<image_soft_token>",
        start: None,
        line: None,
        end: None,
    },
    starts: &["vision_tower.", "multi_modal_projector."],
    gguf: PictureNames {
        layers: "vision_tower.encoder.layers",
        parts: &[
            ("attn_q", "self_attn.q_proj"),
            ("attn_k", "self_attn.k_proj"),
            ("attn_v", "self_attn.v_proj"),
            ("attn_out", "self_attn.out_proj"),
            ("ffn_up", "mlp.fc1"),
            ("ffn_down", "mlp.fc2"),
            ("ln1", "layer_norm1"),
            ("ln2", "layer_norm2"),
        ],
        outside: &[
            ("v.patch_embd", "vision_tower.embeddings.patch_embedding"),
            (
                "v.position_embd",
                "vision_tower.embeddings.position_embedding",
            ),
            ("v.post_ln", "vision_tower.post_layernorm"),
            ("mm.soft_emb_norm", "multi_modal_projector.mm_soft_emb_norm"),
            ("mm.input_projection.weight", OUTPUT),
        ],
        is_turned: false,
    },
    open: |settings, weights| Encoder::open(settings, weights),
};

/// A matrix for rows from the left
const OUTPUT: &str = "multi_modal_projector.mm_input_projection_weight";

struct Encoder {
    input: PatchInput,
    /// A learned vector for each place in the square
    places: Tensor,
    layers: Vec<EncoderLayer>,
    /// After the layers, and after the mean of each group
    norm: AnyNorm,
    group_norm: RmsNorm,
    output: Linear,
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
        let (side, patch) = (vision.size("image_size")?, vision.size("patch_size")?);
        let eps = vision.optional("layer_norm_eps")?.unwrap_or(1e-6);
        vision.only("hidden_act", "gelu_pytorch_tanh")?;
        vision.only("num_channels", 3)?;
        vision.only("vision_use_head", false)?;
        // Each picture gets the same number of tokens.
        let groups = settings.groups.unwrap_or(256);
        let columns = side / patch;
        let group = columns / groups.isqrt().max(1);
        let is_whole = group > 0 && columns * patch == side && (columns / group).pow(2) == groups;
        if hidden % heads != 0 || !is_whole || columns % group != 0 {
            let message = "the sizes in `vision_config` do not fit together";
            return Err(Error::Config(message.into()));
        }
        if [settings.limit("height")?, settings.limit("width")?] != [side; 2] {
            let message = "the size of pictures is not that in `vision_config`";
            return Err(Error::Settings(message.into()));
        }
        let cut = Cut {
            patch,
            group,
            fit: Fit::Square(side),
            filter: Filter::Linear,
            is_spatial: false,
            sees_ahead: true,
        };

        // Newer versions of Transformers leave out a part of the names.
        if weights.has("vision_tower.vision_model.post_layernorm.weight") {
            weights.rename(&[("vision_tower.", "vision_tower.vision_model.")]);
        }
        let norm = Norm::layer(eps);
        let name = |part: &str| format!("vision_tower.{part}");
        let layer = |index: usize| {
            let name = |part: &str| name(&format!("encoder.layers.{index}.{part}"));
            let linear = |part, out, r#in| weights.linear(&name(part), out, r#in, true);
            let input = ["q", "k", "v"].map(|part| name(&format!("self_attn.{part}_proj")));
            Ok(EncoderLayer {
                heads,
                key_heads: heads,
                input: EncoderLayer::input(weights, &input, hidden, true)?,
                output: linear("self_attn.out_proj", hidden, hidden)?,
                norms: [
                    weights.norm(&name("layer_norm1"), hidden, norm)?,
                    weights.norm(&name("layer_norm2"), hidden, norm)?,
                ],
                feed_forward: Box::new(Plain::new(
                    linear("mlp.fc1", inner, hidden)?,
                    linear("mlp.fc2", hidden, inner)?,
                    Between::GeluTanh,
                )),
            })
        };
        let colors = [
            settings.colors("image_mean")?,
            settings.colors("image_std")?,
        ];
        let input = name("embeddings.patch_embedding");
        let shape = [hidden, 3, patch, patch];
        let weight = weights.tensor_as(&format!("{input}.weight"), &shape, DType::F32)?;
        let weight = weight.reshape([hidden, 3 * patch * patch])?;
        let bias = weights.tensor_as(&format!("{input}.bias"), &[hidden], DType::F32)?;
        let turned = weights.tensor(OUTPUT, &[hidden, settings.hidden])?;
        let shape = [settings.hidden, hidden];
        let output = Tensor::zeros(shape, turned.dtype(), turned.device())?;
        output.copy_from(&turned.transpose(0, 1)?)?;
        let places = name("embeddings.position_embedding.weight");
        let encoder = Self {
            input: PatchInput::new(colors, weight, Some(bias))?,
            places: weights.tensor_as(&places, &[columns * columns, hidden], DType::F32)?,
            layers: (0..layers).map(layer).collect::<Result<_>>()?,
            norm: weights.norm(&name("post_layernorm"), hidden, norm)?,
            group_norm: weights.rms_norm(
                "multi_modal_projector.mm_soft_emb_norm",
                hidden,
                Norm {
                    offset: 1.0,
                    ..Norm::rms(eps)
                },
            )?,
            output: Linear::new(output, None),
            dtype: weights.dtype(),
        };
        Ok((cut, Box::new(encoder)))
    }
}

impl Vision for Encoder {
    fn forward(&self, patches: &Patches) -> nn::Result<Tensor> {
        let places = patches.places();
        let places = places.map(|[row, column]| (row * patches.columns + column) as i32);
        let places: Vec<_> = places.collect();
        let places = Tensor::from_slice(&places, [places.len()], self.places.device())?;
        let x = self.input.forward(patches)?;
        let mut x = add(&x, &embedding(&places, &self.places)?)?.cast(self.dtype)?;
        for layer in &self.layers {
            x = layer.forward(&x, None)?;
        }
        let x = self.norm.forward(&x)?;
        // The mean of each group, in more digits
        let (hidden, group) = (x.shape()[1], patches.group * patches.group);
        let groups = patches.count() / group;
        let x = x.cast(DType::F32)?.reshape([groups, group, hidden])?;
        let x = mean(&x, 1)?.reshape([groups, hidden])?.cast(self.dtype)?;
        self.output.forward(&self.group_norm.forward(&x)?)
    }
}
