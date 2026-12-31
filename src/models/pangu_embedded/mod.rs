//! openPangu Embedded from Huawei.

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
    model_type: "PanguEmbedded",
    compared: &[
        "https://huggingface.co/openpangu/openPangu-Embedded-1B-V1.1/tree/15303183d77bc735f5f5cceb317d4d904d716cad",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    Decoder::build(&config.sizes, weights, |_, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let mlp = format!("{name}.mlp");
        let gated = Gated::open(weights, &mlp, config.sizes.hidden, config.inner)?;
        Ok((Box::new(attention), Box::new(gated)))
    })
}
