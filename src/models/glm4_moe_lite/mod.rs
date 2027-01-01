//! GLM 4.7 Flash from Z.ai, which has the same layers as DeepSeek V3.

use super::{ModelKind, deepseek_v3};
use crate::chat::think;

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "glm4_moe_lite",
    compared: &[
        "https://huggingface.co/zai-org/GLM-4.7-Flash/tree/7dd20894a642a0aa287e9827cb1a1f7f91386b67",
    ],
    build: deepseek_v3::build,
    gguf: Some(deepseek_v3::GGUF),
    pictures: None,
    format: think,
};
