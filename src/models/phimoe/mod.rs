//! Phi from Microsoft, with experts.

use super::{ModelKind, mixtral};
use crate::{Decoder, Result, chat::think, config::Settings, layers::Shares, weights::Weights};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "phimoe",
    compared: &[
        "https://huggingface.co/microsoft/Phi-tiny-MoE-instruct/tree/2fe50e88d0e2a5a132563815686ea0dcc8e252b5",
        "https://huggingface.co/microsoft/Phi-mini-MoE-instruct/tree/f620b32c0d3e8f7e76f57ccdaa88e0df8bc8bfcd",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

fn build(mut settings: Settings, weights: &Weights) -> Result<Decoder> {
    let mut config = mixtral::Config::read(&mut settings, weights.device())?;
    config.sizes.norm.centered = true;
    let bias = settings.optional("attention_bias")?.unwrap_or(false);
    config.attention.bias = bias;
    config.attention.output_bias = bias;
    let noise: f32 = settings.optional("router_jitter_noise")?.unwrap_or(0.01);
    config.experts.shares = Shares::Pair(2.0 * noise);
    // It can be seen in the file.
    settings.ignore(&["lm_head_bias"]);
    // Only for training
    settings.ignore(&["expert_dropout", "hidden_dropout", "input_jitter_noise"]);
    settings.finish()?;
    mixtral::open(&config, weights)
}
