//! Ministral 3 and Devstral 2 from Mistral.

mod vision;

use super::{ModelKind, mistral};
use crate::chat::between;

use crate::weights::Names;
pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "ministral3",
    compared: &[
        "https://huggingface.co/mistralai/Devstral-Small-2-24B-Instruct-2512/tree/d9ff3a2e073c5593f4d4fef4513eb067e862839f",
        "https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2",
        "https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16/tree/ef287ce8b4b5f858eaf679e9d6402265beb8624f",
        "https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512/tree/d5c22c88d8d86ab6a1eb7a0a804720a111810dee",
    ],
    build: mistral::build,
    gguf: Some(Names {
        arch: &["mistral3"],
        parts: &[],
        is_turned: true,
    }),
    pictures: Some(vision::PICTURES),
    format: |tokenizer| between(tokenizer, ["[THINK]", "[/THINK]"], false),
};
