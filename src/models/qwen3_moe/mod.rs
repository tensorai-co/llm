//! Qwen3 from Alibaba, with experts.

mod config;
mod experts;

use self::{config::Config, experts::Experts};
use crate::{
    Decoder, Result,
    config::Settings,
    decoder::FeedForward,
    layers::{Attention, Gated},
    weights::Weights,
};

pub(super) fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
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
