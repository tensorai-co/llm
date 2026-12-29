//! OLMoE from Ai2, with experts.

use super::{ModelKind, olmo2};
use crate::chat::think;

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "olmoe",
    compared: &[
        "https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct/tree/b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e",
    ],
    build: olmo2::build,
    format: think,
};
