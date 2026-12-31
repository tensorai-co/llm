//! BitNet from Microsoft. Its weights are only -1, 0 and 1.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::{Activation, Attention, Gated},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "bitnet",
    compared: &[
        "https://huggingface.co/microsoft/bitnet-b1.58-2B-4T/tree/04c3b9ad9361b824064a1f25ea60a8be9599b127",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    weights.rename(&[(".self_attn.output_norm.", ".self_attn.attn_sub_norm.")]);
    let (hidden, inner) = (config.sizes.hidden, config.inner);
    Decoder::build(&config.sizes, weights, |_, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let mlp = format!("{name}.mlp");
        let norm = weights.rms_norm(&format!("{mlp}.ffn_sub_norm"), inner, config.sizes.norm)?;
        let gated = Gated::open(weights, &mlp, hidden, inner)?
            .activation(Activation::Squares)
            .norm(norm);
        Ok((Box::new(attention), Box::new(gated)))
    })
}
