//! Qwen3.5 to Qwen3.8 from Alibaba, with experts.

use super::{ModelKind, qwen3_next::hybrid};
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::Inputs,
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "qwen3_5_moe",
    compared: &[
        "https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8/tree/c653bba46dfa06e9658dcc0b0dc87fe4685f14a2",
        "https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8/tree/9d1823d2dee688a6b25e77009dc727688c44936e",
    ],
    build,
    gguf: Some(Names {
        arch: &["qwen35moe"],
        parts: super::qwen3_next::hybrid::PARTS,
        is_turned: false,
    }),
    pictures: Some(super::qwen3_5::vision::PICTURES),
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    hybrid::build(settings, weights, Inputs::Separate)
}
