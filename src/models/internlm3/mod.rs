//! InternLM3 from the Shanghai AI Laboratory. It is a Llama with two settings of its own.

use super::{ModelKind, llama};
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "internlm3",
    compared: &[
        "https://huggingface.co/internlm/internlm3-8b-instruct/tree/28c99415adaf61767bd1c619f4f99f308fdfd223",
    ],
    build,
    gguf: Some(Names {
        arch: &["llama"],
        parts: &[],
        is_turned: true,
    }),
    pictures: None,
    format: think,
};

fn build(mut settings: Settings, weights: &Weights) -> Result<Decoder> {
    settings.only("bias", false)?;
    settings.only("qkv_bias", false)?;
    llama::build(settings, weights)
}
