//! Mistral Small 3 and Magistral Small from Mistral.

mod config;
mod vision;

use self::config::Config;
pub(super) use self::vision::PICTURES;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::between,
    config::Settings,
    layers::{Attention, Gated},
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "mistral",
    compared: &[
        "https://huggingface.co/unsloth/Magistral-Small-2509/tree/dcfa8f675a2adaea5dad53b32c0c948b47c02f55",
        "https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/tree/6422280d08bb8453a133c022ef110d6fdef41559",
        "https://huggingface.co/unsloth/Mistral-Small-3.2-24B-Instruct-2506/tree/3ed8d341b53ea3d0e4194689905477688a6cf733",
        "https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/tree/8f4e4ef338fcc155464a42e15580e27a3bc91dd9",
    ],
    build,
    gguf: Some(Names {
        arch: &["llama", "mistral3"],
        parts: &[],
        is_turned: true,
    }),
    pictures: Some(PICTURES),
    format: |tokenizer| between(tokenizer, ["[THINK]", "[/THINK]"], false),
};

pub(super) fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    for start in ["", "model."] {
        let part = |name| format!("{start}{name}.");
        weights.ignore_parts(&[&part("vision_tower"), &part("multi_modal_projector")]);
    }
    Decoder::build(&config.sizes, weights, |_, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let mlp = format!("{name}.mlp");
        let gated = Gated::open(weights, &mlp, config.sizes.hidden, config.inner)?;
        Ok((Box::new(attention), Box::new(gated)))
    })
}
