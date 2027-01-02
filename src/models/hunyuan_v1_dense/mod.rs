//! Hunyuan from Tencent, without experts.

mod config;

pub(in crate::models) use self::config::Config;
use tokenizer::Tokenizer;

use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::{Format, tags},
    config::Settings,
    layers::{Attention, Gated},
    weights::{Names, Weights},
};

/// Weights here, and in the files
pub(in crate::models) const NAMES: &[(&str, &str)] = &[
    (".q_norm.", ".query_layernorm."),
    (".k_norm.", ".key_layernorm."),
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "hunyuan_v1_dense",
    compared: &[
        "https://huggingface.co/tencent/Hunyuan-7B-Instruct/tree/6fd6ecb05e76589bc43b79f49e3619445c6b4593",
        "https://huggingface.co/tencent/Hunyuan-4B-Instruct/tree/167d1128f3f49ab2b644afe494428526309f12cb",
        "https://huggingface.co/tencent/Hunyuan-1.8B-Instruct/tree/de940610ab5d45b4fedbd37e08444d0dc502837c",
        "https://huggingface.co/tencent/Hunyuan-0.5B-Instruct/tree/2359fb220c010e9d6d62c62d466f0eda179c2cf3",
    ],
    build,
    gguf: Some(Names {
        arch: &["hunyuan-dense"],
        parts: &[],
        is_turned: false,
    }),
    pictures: None,
    format,
};

/// The smaller models have tokens for some of these, but write them as text.
pub(in crate::models) fn format(tokenizer: &Tokenizer) -> Box<dyn Format> {
    tags(
        tokenizer,
        ["<think>", "</think>"],
        ["<answer>", "</answer>"],
    )
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    weights.rename(NAMES);
    Decoder::build(&config.sizes, weights, |_, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let mlp = format!("{name}.mlp");
        let gated = Gated::open(weights, &mlp, config.sizes.hidden, config.inner)?;
        Ok((Box::new(attention), Box::new(gated)))
    })
}
