//! Gemma 3 from Google. Most layers see only a part of the earlier positions.

mod config;
mod vision;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{Common, NormNames},
    layers::{Activation, Attention, Gated},
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "gemma3",
    compared: &[
        "https://huggingface.co/unsloth/gemma-3-270m-it/tree/23cf460f6bb16954176b3ddcc8d4f250501458a9",
        "https://huggingface.co/unsloth/gemma-3-1b-it/tree/5b11413a10db4e486ef16a20101fd028f8f2499c",
        "https://huggingface.co/unsloth/gemma-3-12b-it/tree/9478e665381f42974aa06177b019352fb6291876",
        "https://huggingface.co/unsloth/gemma-3-4b-it/tree/bf46152c47f5dd20b896357cb51abc4c03b8ee8c",
    ],
    build,
    gguf: Some(Names {
        arch: &["gemma3"],
        parts: &[
            ("ffn_norm", "pre_feedforward_layernorm"),
            ("post_ffw_norm", "post_feedforward_layernorm"),
            ("post_attention_norm", "post_attention_layernorm"),
        ],
        is_turned: false,
    }),
    pictures: Some(vision::PICTURES),
    format: think,
};

/// Both what a part of a layer gets and what it gives are normalized.
pub(super) const NORMS: [NormNames; 2] = [
    NormNames {
        before: Some("input_layernorm"),
        after: Some("post_attention_layernorm"),
    },
    NormNames {
        before: Some("pre_feedforward_layernorm"),
        after: Some("post_feedforward_layernorm"),
    },
];

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    // For pictures
    weights.ignore_parts(&["vision_tower.", "multi_modal_projector."]);
    weights.ignore_parts(&["model.vision_tower.", "model.multi_modal_projector."]);
    let sizes = &config.sizes;
    Decoder::build_layers(sizes, weights, |index, name| {
        let attention = config.attention[index].clone();
        let attention = Attention::open(weights, &format!("{name}.self_attn"), attention)?;
        let gated = Gated::open(weights, &format!("{name}.mlp"), sizes.hidden, config.inner)?;
        let gated = gated.activation(Activation::GeluTanh);
        let parts = (Box::new(attention) as _, Box::new(gated) as _);
        Ok(Box::new(Common::open(weights, name, sizes, &NORMS, parts)?))
    })
}
