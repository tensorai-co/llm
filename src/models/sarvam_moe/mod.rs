//! Sarvam 30B, which has the layers of Ling 2.0.

use super::{ModelKind, bailing_moe};
use crate::chat::think;

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "sarvam_moe",
    compared: &[
        "https://huggingface.co/sarvamai/sarvam-30b-fp8/tree/2539d9c6e243087021bedd20cbfdb6e1a404138e",
    ],
    build: bailing_moe::build,
    gguf: Some(bailing_moe::GGUF),
    pictures: None,
    format: think,
};
