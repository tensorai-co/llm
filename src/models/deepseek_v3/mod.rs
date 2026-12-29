//! DeepSeek V3 and R1, and smaller models of the same type from other publishers.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::FeedForward,
    layers::{Experts, Gated, LatentAttention},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "deepseek_v3",
    compared: &[
        "https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-bf16/tree/189fff27a1dee68473960c3d5bca53e0e07a3191",
        "https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B/tree/99ef74e635fb6bf2509ff52760818ea10e8f72c8",
        "https://huggingface.co/ByteDance-Seed/academic-ds-9B/tree/2a205727f616995ad4aba57806f8e2d0d2f28743",
    ],
    build,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    // Layers that guess several tokens at once
    for index in 0..config.guessing {
        let index = config.sizes.layers + index;
        weights.ignore_parts(&[&format!("model.layers.{index}.")]);
    }
    let hidden = config.sizes.hidden;
    Decoder::build(&config.sizes, weights, |index, layer| {
        let name = format!("{layer}.self_attn");
        // The same can be found from the settings.
        weights.ignore(&format!("{name}.rotary_emb.inv_freq"));
        let attention = LatentAttention::open(weights, &name, config.attention.clone())?;
        let name = format!("{layer}.mlp");
        let feed_forward: Box<dyn FeedForward> = if index < config.first {
            Box::new(Gated::open(weights, &name, hidden, config.inner)?)
        } else {
            Box::new(Experts::open(weights, &name, &config.experts)?)
        };
        Ok((Box::new(attention), feed_forward))
    })
}
