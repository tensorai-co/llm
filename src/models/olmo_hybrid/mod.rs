//! Olmo Hybrid from Ai2. Most layers have linear attention.

use super::{ModelKind, olmo2};
use crate::chat::think;

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "olmo_hybrid",
    compared: &[
        "https://huggingface.co/allenai/Olmo-Hybrid-Instruct-SFT-7B/tree/15ec262d91de5a2729e445a1c190c17573239a8a",
    ],
    build: olmo2::build,
    gguf: None,
    pictures: None,
    format: think,
};
