//! Qwen3.5 to Qwen3.8 from Alibaba, without experts.

pub(super) mod vision;

use super::{ModelKind, qwen3_next::hybrid};
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::Inputs,
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "qwen3_5",
    compared: &[
        "https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/c3a462cc3d38cf351f3b26cbd763469eeb74ef81",
        "https://huggingface.co/Qwen/Qwen3.6-27B-FP8/tree/a56219b8202864dc6d3e565be5ff1eea01f54cb4",
        "https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc",
        "https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17",
        "https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        "https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
        "https://huggingface.co/Qwen/Qwen3.5-27B-FP8/tree/97f5941bf617e31c5e237364a8602ce3f03a551a",
    ],
    build,
    gguf: Some(Names {
        arch: &["qwen35"],
        parts: super::qwen3_next::hybrid::PARTS,
        is_turned: false,
    }),
    pictures: Some(vision::PICTURES),
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    hybrid::build(settings, weights, Inputs::Separate)
}
