//! FlexOlmo from Ai2. Each position uses all experts, which were trained on their own.

use super::{ModelKind, olmo2};
use crate::chat::think;

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "flex_olmo",
    compared: &[
        "https://huggingface.co/allenai/FlexOlmo-7x7B-1T/tree/0dabfa2e5fd7d8c4bec7e3d3b1a05608255fb096",
    ],
    build: olmo2::build,
    gguf: None,
    pictures: None,
    format: think,
};
