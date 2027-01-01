//! Gemma 4 from Google.

mod attention;
mod config;
mod experts;
mod extra;
mod vision;

use nn::{DType, RmsNorm, add};

pub(in crate::models) use self::{
    attention::Attention,
    config::{Attention as AttentionConfig, Kind, read_kinds, source},
    extra::{AddExtra, PerLayer},
};
use self::{config::Config, experts::Experts};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::between,
    config::Settings,
    decoder::{FeedForward, Layer, LayerCache, Room, Step, Sum, times},
    layers::{Activation, Gated},
    weights::{Names, Weights},
};

/// Parts of a layer in GGUF files and here
const PARTS: &[(&str, &str)] = &[
    ("ffn_norm", "pre_feedforward_layernorm"),
    ("post_ffw_norm", "post_feedforward_layernorm"),
    ("post_attention_norm", "post_attention_layernorm"),
    ("inp_gate", "per_layer_input_gate"),
    ("proj", "per_layer_projection"),
    ("post_norm", "post_per_layer_input_norm"),
    ("layer_output_scale.weight", "layer_scalar"),
    ("post_ffw_norm_1", "post_feedforward_layernorm_1"),
    ("pre_ffw_norm_2", "pre_feedforward_layernorm_2"),
    ("post_ffw_norm_2", "post_feedforward_layernorm_2"),
    ("ffn_gate_inp", "router.proj"),
    ("ffn_gate_inp.scale", "router.scale"),
    ("ffn_down_exps.scale", "router.per_expert_scale"),
    ("ffn_gate_up_exps", "experts.{}.gate_up_proj"),
    ("ffn_down_exps", "experts.{}.down_proj"),
];

pub(super) const GGUF: Names = Names {
    arch: &["gemma4"],
    parts: PARTS,
    is_turned: false,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "gemma4",
    compared: &[
        "https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475",
        "https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52",
        "https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c",
        "https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37",
    ],
    build,
    gguf: Some(GGUF),
    pictures: Some(vision::PICTURES),
    format: |tokenizer| between(tokenizer, ["<|channel>", "<channel|>"], true),
};

/// A layer that normalizes both what its parts get and what they give.
struct Gemma {
    attention: Attention,
    /// Before and after attention
    attention_norms: [RmsNorm; 2],
    gated: Gated,
    /// The same for the feed-forward part
    gated_norms: [RmsNorm; 2],
    /// Next to `gated`, and what normalizes the result of that one
    experts: Option<(Experts, RmsNorm)>,
    extra: Option<AddExtra>,
    factor: f32,
}

impl Gemma {
    fn open(weights: &Weights, layer: &str, index: usize, config: &Config) -> Result<Self> {
        let sizes = &config.sizes;
        let name = |part: &str| format!("{layer}.{part}");
        let norm = |part| weights.rms_norm(&name(part), sizes.hidden, sizes.norm);
        let attention = match config.kinds[index] {
            Kind::Sliding => &config.sliding,
            Kind::Full => &config.full,
        };
        let inner = if index < config.first_shared {
            config.inner
        } else {
            config.inner_shared
        };
        let experts = |experts| -> Result<_> {
            let experts = Experts::open(weights, layer, experts, sizes)?;
            Ok((experts, norm("post_feedforward_layernorm_1")?))
        };
        let extra = |size| AddExtra::open(weights, layer, sizes, size);
        let factor = weights.tensor_as(&name("layer_scalar"), &[1], DType::F32)?;
        Ok(Self {
            attention: Attention::open(
                weights,
                &name("self_attn"),
                (attention.clone(), sizes),
                (index, config.source(index)),
            )?,
            attention_norms: [norm("input_layernorm")?, norm("post_attention_layernorm")?],
            gated: Gated::open(weights, &name("mlp"), sizes.hidden, inner)?
                .activation(Activation::GeluTanh),
            gated_norms: [
                norm("pre_feedforward_layernorm")?,
                norm("post_feedforward_layernorm")?,
            ],
            experts: config.experts.as_ref().map(experts).transpose()?,
            extra: config.extra.map(extra).transpose()?,
            factor: factor.to_vec::<f32>()?[0],
        })
    }
}

impl Layer for Gemma {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let [before, after] = &self.attention_norms;
        let (x, y) = x.normalized(before)?;
        let y = self.attention.forward(&y, step)?;
        let x = add(&x, &after.forward(&y)?)?;

        let [before, after] = &self.gated_norms;
        let mut y = self.gated.forward(&before.forward(&x)?)?;
        if let Some((experts, norm)) = &self.experts {
            y = add(&norm.forward(&y)?, &experts.forward(&x)?)?;
        }
        let mut x = add(&x, &after.forward(&y)?)?;

        if let (Some(layer), Some(extra)) = (&self.extra, step.extra) {
            x = layer.forward(&x, index, extra)?;
        }
        Ok(times(x, self.factor)?.into())
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        self.attention.cache(room)
    }
}

pub(super) fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    // For pictures and sound
    let others = ["audio_tower", "vision_tower", "vision_embedder"];
    for name in others.into_iter().chain(["embed_audio", "embed_vision"]) {
        weights.ignore_parts(&[&format!("model.{name}.")]);
    }
    let decoder = Decoder::build_layers(&config.sizes, weights, |index, name| {
        Ok(Box::new(Gemma::open(weights, name, index, &config)?))
    })?;
    let Some(size) = config.extra else {
        return Ok(decoder);
    };
    Ok(decoder.with_extra(PerLayer::open(weights, &config.sizes, size)?))
}
