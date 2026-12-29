//! Qwen3 from Alibaba, with experts.

mod config;
mod experts;

use self::{config::Config, experts::Experts};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::FeedForward,
    layers::{Attention, Gated},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "qwen3_moe",
    compared: &[
        "https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/tree/d206ba732169f29bb77fbf80fc2c4b81d4d30782",
    ],
    build,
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
            Box::new(Experts::open(weights, &mlp, &config)?)
        };
        Ok((Box::new(attention), feed_forward))
    })
}
