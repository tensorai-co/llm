//! Tri from Trillion Labs: Llama, where every fourth layer does not know where each position is,
//! but gets sharper from one to the next.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::{Attention, Gated},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "trillion",
    compared: &[
        "https://huggingface.co/trillionlabs/Tri-70B-preview-SFT/tree/c5f36c948d5b4029f98964c424deb4f86136c32c",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    Decoder::build(&config.sizes, weights, |index, name| {
        let mut attention = config.attention.clone();
        if (index + 1).is_multiple_of(config.every) {
            attention.rope = config.sharper.clone();
        }
        let attention = Attention::open(weights, &format!("{name}.self_attn"), attention)?;
        let mlp = format!("{name}.mlp");
        let gated = Gated::open(weights, &mlp, config.sizes.hidden, config.inner)?;
        Ok((Box::new(attention), Box::new(gated)))
    })
}
