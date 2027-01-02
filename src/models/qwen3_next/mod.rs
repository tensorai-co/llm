//! Qwen3-Next from Alibaba: linear attention in most layers, and experts.
//!
//! Qwen3.5 and later models are built in the same way, from [`hybrid`].

pub(super) mod hybrid;

use super::ModelKind;
use crate::{Decoder, Result, chat::think, config::Settings, layers::Inputs, weights::Weights};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "qwen3_next",
    compared: &[
        "https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct-FP8/tree/c5f5f263bdd5cc134092897864e8905d8fe7b928",
        "https://huggingface.co/Qwen/Qwen3-Coder-Next-FP8/tree/da6e2ed27304dd39abadd9c82ef50e8de67bdd4c",
        "https://huggingface.co/VillanovaAI/Villanova2-15B-A3B/tree/506434ce573c46b0c881ad8b4b89392866be03ec",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    hybrid::build(settings, weights, Inputs::ByHead)
}
