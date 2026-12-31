//! Mixtral from Mistral AI, and models of the same type from other publishers.

mod config;

pub(super) use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::{Attention, Experts},
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "mixtral",
    compared: &[
        "https://huggingface.co/kakaocorp/kanana-1.5-15.7b-a3b-instruct/tree/df9d415c38e198149a65957cb4dec6cf2a7ba162",
    ],
    build,
    gguf: Some(Names {
        arch: &["llama"],
        parts: &[],
        is_turned: true,
    }),
    pictures: None,
    format: think,
};

fn build(mut settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(&mut settings, weights.device())?;
    // Only for training
    settings.ignore(&["router_jitter_noise"]);
    settings.finish()?;
    open(&config, weights)
}

pub(super) fn open(config: &Config, weights: &Weights) -> Result<Decoder> {
    weights.rename(&[
        (".mlp.", ".block_sparse_moe."),
        (".gate_proj.", ".w1."),
        (".down_proj.", ".w2."),
        (".up_proj.", ".w3."),
    ]);
    Decoder::build(&config.sizes, weights, |_, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let experts = Experts::open(weights, &format!("{name}.mlp"), &config.experts)?;
        Ok((Box::new(attention), Box::new(experts)))
    })
}
