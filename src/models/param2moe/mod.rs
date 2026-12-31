//! Param 2 from BharatGen, which has the same layers as Ling 2.

use super::{ModelKind, bailing_moe};
use crate::chat::think;

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "param2moe",
    compared: &[
        "https://huggingface.co/arunmcops/Param2-17B-A2.4B-Thinking-GGUF/blob/2245b8460a7956d2153815b7495880a804c1ae5a/Param2-17B-A2.4B-Thinking-Q8_0.gguf",
    ],
    build: bailing_moe::build,
    gguf: Some(bailing_moe::GGUF),
    pictures: None,
    format: think,
};
