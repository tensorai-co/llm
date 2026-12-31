//! Spark from iFlytek. Most layers see only a part of the earlier positions.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::{Activation, Attention, Gated},
    weights::{Names, Weights},
};

/// Weights here, and in the files
const NAMES: &[(&str, &str)] = &[
    ("model.embed_tokens.", "model.embedding."),
    (".self_attn.qkv_proj.", ".self_attn.q_k_v_proj."),
    (".self_attn.o_proj.", ".self_attn.out_proj."),
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "spark2_5",
    compared: &[
        "https://huggingface.co/XHToken/Spark-X2.6-4B/tree/12ccdad6047e5a42fc84915b73ec854b50b6cba5",
        "https://huggingface.co/XHToken/Spark-X2.6-1.7B/tree/68502687140ab16c523253f667bc9c74265da7e0",
        "https://huggingface.co/XHToken/Spark-X2.5-4B/tree/607bb1f124c3fa3377fdb01a636ef1b76acf7e00",
        "https://huggingface.co/XHToken/Spark-X2.5-1.7B/tree/7552f08b85980cb9fe68c29213554293cb79bc07",
    ],
    build,
    gguf: Some(Names {
        arch: &["spark2_5"],
        parts: &[
            ("attn_qkv", "self_attn.qkv_proj"),
            ("attn_gate", "self_attn.g_proj"),
        ],
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    weights.rename(NAMES);
    Decoder::build(&config.sizes, weights, |index, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention[index].clone())?;
        let mlp = format!("{name}.mlp");
        let gated = Gated::open(weights, &mlp, config.sizes.hidden, config.inner)?;
        Ok((
            Box::new(attention),
            Box::new(gated.activation(Activation::Gelu)),
        ))
    })
}
