//! Mellum from JetBrains. Most layers see only a part of the earlier positions.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::{Attention, Experts},
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "mellum",
    compared: &[
        "https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Instruct/tree/f9626ec67e04619c0a7af7db7ee6c4aa576440a2",
        "https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking/tree/92ddae9fc7665e9f801d141d2e5a6b2caf2460c4",
    ],
    build,
    gguf: Some(Names {
        arch: &["mellum"],
        parts: &[],
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    // Layers that guess several tokens at once
    weights.ignore_parts(&["mtp."]);
    Decoder::build(&config.sizes, weights, |index, name| {
        let attention = config.attention[index].clone();
        let attention = Attention::open(weights, &format!("{name}.self_attn"), attention)?;
        let name = format!("{name}.mlp");
        let has_experts = config.has_experts[index];
        let experts = &config.experts;
        let feed_forward = Experts::open_some(weights, &name, has_experts, config.inner, experts)?;
        Ok((Box::new(attention), feed_forward))
    })
}
