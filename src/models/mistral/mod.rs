//! Mistral Small 3 and Magistral Small from Mistral.

mod config;

use self::config::Config;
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
    compared: &[],
    build,
    gguf: Some(Names {
        arch: &["llama", "mistral3"],
        parts: &[],
        is_turned: true,
    }),
    pictures: None,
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
