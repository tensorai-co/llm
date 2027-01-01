//! Seed-OSS from ByteDance, which has the same layers as Llama.

use super::{ModelKind, llama};
use crate::{chat::between, weights::Names};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "seed_oss",
    compared: &[
        "https://huggingface.co/ByteDance-Seed/Seed-OSS-36B-Instruct/tree/811c816cef800da6502fd2d8c6e2f133a62d8e91",
    ],
    build: llama::build,
    gguf: Some(Names {
        arch: &["seed_oss"],
        parts: &[("post_attention_norm", "post_attention_layernorm")],
        is_turned: false,
    }),
    pictures: None,
    format: |tokenizer| between(tokenizer, ["<seed:think>", "</seed:think>"], false),
};
