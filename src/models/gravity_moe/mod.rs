//! Gravity from Trillion Labs, which has the same layers as DeepSeek V3.

use super::{ModelKind, deepseek_v3};
use crate::chat::think;

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "gravity_moe",
    compared: &[
        "https://huggingface.co/trillionlabs/Gravity-30B-A5B-Preview/tree/4aec2238fef2c7e8adb8bed5f2b7a4198a265163",
        "https://huggingface.co/trillionlabs/Gravity-16B-A3B-Base/tree/7b083f1032d524a4703d485741542b2dc2df9963",
    ],
    build: deepseek_v3::build,
    gguf: None,
    pictures: None,
    format: think,
};
