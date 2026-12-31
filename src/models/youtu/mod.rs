//! Youtu-LLM from Tencent: the attention of DeepSeek V3, without experts.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::{Gated, LatentAttention},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "youtu",
    compared: &[
        "https://huggingface.co/tencent/Youtu-LLM-2B/tree/d69af0fc88814aafe7528eda55b63283c7790931",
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
        let attention = LatentAttention::open(weights, &attention, config.attention.clone())?;
        let mlp = format!("{name}.mlp");
        let gated = Gated::open(weights, &mlp, config.sizes.hidden, config.inner)?;
        Ok((Box::new(attention), Box::new(gated)))
    })
}
