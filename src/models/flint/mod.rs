//! Flint from Recursive. Attention can go nowhere, and only layers with a window know where each
//! position is.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::{Attention, Experts},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "flint",
    compared: &[
        "https://huggingface.co/RecursiveSI/flint-v1.1/tree/db1fdc0fbffecf3b1df4fa2b0d44b75e5237e469",
        "https://huggingface.co/RecursiveSI/flint/tree/2a247be0c0aec895ccb0ac7ca92229ec6df37288",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    weights.rename(&[
        // Transformers has the first name.
        (".self_attn.sinks", ".self_attn.softmax_offset"),
        (".shared_experts.", ".shared_expert."),
    ]);
    Decoder::build(&config.sizes, weights, |index, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention[index].clone())?;
        let mlp = format!("{name}.mlp");
        let has_experts = !config.plain_layers.contains(&index);
        let experts = &config.experts;
        let feed_forward = Experts::open_some(weights, &mlp, has_experts, config.inner, experts)?;
        Ok((Box::new(attention), feed_forward))
    })
}
