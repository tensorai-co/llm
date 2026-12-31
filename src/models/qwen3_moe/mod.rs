//! Qwen3 from Alibaba, with experts.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::FeedForward,
    layers::{Attention, Experts, Gated},
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "qwen3_moe",
    compared: &[
        "https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8/tree/dcaee4d4dfc5ee71ad501f01f530e5652438fde0",
        "https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/tree/d206ba732169f29bb77fbf80fc2c4b81d4d30782",
    ],
    build,
    gguf: Some(Names {
        arch: &["qwen3moe"],
        parts: &[],
        is_turned: false,
    }),
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    Decoder::build(&config.sizes, weights, |index, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let mlp = format!("{name}.mlp");
        let feed_forward: Box<dyn FeedForward> = if config.plain_layers.contains(&index) {
            let hidden = config.sizes.hidden;
            Box::new(Gated::open(weights, &mlp, hidden, config.inner)?)
        } else {
            Box::new(Experts::open(weights, &mlp, &config.experts)?)
        };
        Ok((Box::new(attention), feed_forward))
    })
}
