//! Ling from Ant Group.

mod config;

pub(super) use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::{Attention, Experts},
    weights::{Names, Weights},
};

/// Parts of a layer in GGUF files and here
const PARTS: &[(&str, &str)] = &[
    ("attn_qkv", "self_attn.qkv_proj"),
    ("ffn_gate_shexp", "mlp.shared_experts.gate_proj"),
    ("ffn_up_shexp", "mlp.shared_experts.up_proj"),
    ("ffn_down_shexp", "mlp.shared_experts.down_proj"),
];

pub(super) const GGUF: Names = Names {
    arch: &["bailingmoe2"],
    parts: PARTS,
    is_turned: false,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "bailing_moe",
    compared: &[
        "https://huggingface.co/inclusionAI/Ling-mini-2.0/tree/a810f6416bc4e1e29c9d7f271dd2fa7e56e71eab",
        "https://huggingface.co/inclusionAI/Ling-lite-1.5/tree/ef1ac33ce4c3dca4bc01873b2030e6a264c5ef99",
        "https://huggingface.co/inclusionAI/Ling-lite/tree/d80333a0f637caa11a37629af46e0c0cf387de45",
    ],
    build,
    gguf: Some(GGUF),
    pictures: None,
    format: think,
};

/// Parts of the names here and in the files
pub(super) const RENAMED: &[(&str, &str)] = &[
    ("model.embed_tokens.", "model.word_embeddings."),
    (".self_attn.qkv_proj.", ".attention.query_key_value."),
    (".self_attn.q_norm.", ".attention.query_layernorm."),
    (".self_attn.k_norm.", ".attention.key_layernorm."),
    (".self_attn.o_proj.", ".attention.dense."),
    (".gate.e_score_correction_bias", ".gate.expert_bias"),
];

pub(super) fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    weights.rename(RENAMED);
    Decoder::build(&config.sizes, weights, |index, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let name = format!("{name}.mlp");
        let has_experts = index >= config.first;
        let experts = &config.experts;
        let feed_forward = Experts::open_some(weights, &name, has_experts, config.inner, experts)?;
        Ok((Box::new(attention), feed_forward))
    })
}
