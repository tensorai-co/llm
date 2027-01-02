//! JoyAI Flash from JD, which has the same layers as DeepSeek V3.

use super::{ModelKind, deepseek_v3};
use crate::chat::think;

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "joyai_llm_flash",
    compared: &[
        "https://huggingface.co/jdopensource/JoyAI-LLM-Flash-FP8/tree/b8fbd0987c0b9ef6a7e9bdaeabe219d0bfd3907b",
    ],
    build: deepseek_v3::build,
    gguf: None,
    pictures: None,
    format: think,
};
