//! Kimi Linear from Moonshot AI. Most layers use linear attention, and nothing knows where each
//! position is.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::Mixer,
    layers::{DeltaAttention, Experts, LatentAttention},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "kimi_linear",
    compared: &[
        "https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/tree/e1df551a447157d4658b573f9a695d57658590e9",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings)?;
    // The experts have other names for their layers, but the one for every position does not.
    weights.rename(&[
        (".mlp.", ".block_sparse_moe."),
        (".gate_proj.", ".w1."),
        (".down_proj.", ".w2."),
        (".up_proj.", ".w3."),
        (".shared_experts.w1.", ".shared_experts.gate_proj."),
        (".shared_experts.w2.", ".shared_experts.down_proj."),
        (".shared_experts.w3.", ".shared_experts.up_proj."),
    ]);
    Decoder::build(&config.sizes, weights, |index, layer| {
        let name = format!("{layer}.self_attn");
        let mixer: Box<dyn Mixer> = if config.is_linear[index] {
            Box::new(DeltaAttention::open(weights, &name, config.linear)?)
        } else {
            let attention = config.attention.clone();
            Box::new(LatentAttention::open(weights, &name, attention)?)
        };
        let name = format!("{layer}.mlp");
        let has_experts = index >= config.first;
        let experts = &config.experts;
        let feed_forward = Experts::open_some(weights, &name, has_experts, config.inner, experts)?;
        Ok((mixer, feed_forward))
    })
}
