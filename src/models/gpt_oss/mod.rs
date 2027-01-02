//! gpt-oss from OpenAI.

pub(super) mod chat;
mod config;
mod experts;
mod weights;

use self::{config::Config, experts::Experts};
use super::ModelKind;
use crate::{
    Decoder, Result,
    config::Settings,
    layers::{Attention, AttentionConfig},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "gpt_oss",
    compared: &[
        "https://huggingface.co/openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a",
        "https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee",
    ],
    build,
    gguf: None,
    pictures: None,
    format: chat::open,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    Decoder::build(&config.sizes, weights, |index, name| {
        let attention = AttentionConfig {
            window: config.windows[index],
            ..config.attention.clone()
        };
        let attention = Attention::open(weights, &format!("{name}.self_attn"), attention)?;
        let experts = Experts::open(weights, &format!("{name}.mlp"), &config)?;
        Ok((Box::new(attention), Box::new(experts)))
    })
}
