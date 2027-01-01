//! Qwen3-Next from Alibaba: linear attention in most layers, and experts.
//!
//! Qwen3.5 and later models are built in the same way, from [`hybrid`].

pub(super) mod hybrid;

use super::ModelKind;
use crate::{Decoder, Result, chat::think, config::Settings, layers::Inputs, weights::Weights};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "qwen3_next",
    compared: &[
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
