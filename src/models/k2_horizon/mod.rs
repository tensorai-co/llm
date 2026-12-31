//! K2 Horizon from IFM.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::between_any,
    config::Settings,
    layers::{Attention, Gated},
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "k2_horizon",
    compared: &[
        "https://huggingface.co/IFM/K2-Horizon-7B/tree/5f69be4e0de6f98024536b997f19ec19b547d852",
        "https://huggingface.co/IFM/K2-Horizon-3.7B/tree/be17816c7c029f94a87ffd45602019cc1dfc750c",
        "https://huggingface.co/IFM/K2-Horizon-0.9B/tree/d667db32e733f611f7451679bda97bbd1baa710f",
    ],
    build,
    gguf: Some(Names {
        arch: &["k2-horizon"],
        parts: &[],
        is_turned: false,
    }),
    pictures: None,
    format: |tokenizer| between_any(tokenizer, THINK),
};

/// The more effort, the longer is the reasoning. Each one has tokens of its own.
const THINK: &[[&str; 2]] = &[
    ["<ifm|think>", "</ifm|think>"],
    ["<ifm|think_fast>", "</ifm|think_fast>"],
    ["<ifm|think_faster>", "</ifm|think_faster>"],
];

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    Decoder::build(&config.sizes, weights, |_, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let mlp = format!("{name}.mlp");
        let gated = Gated::open(weights, &mlp, config.sizes.hidden, config.inner)?;
        Ok((Box::new(attention), Box::new(gated)))
    })
}
