//! DeepSeek V3 and R1, and smaller models of the same type from other publishers.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::{Experts, LatentAttention},
    weights::{Names, Weights},
};

/// Parts of a layer in GGUF files and here
const PARTS: &[(&str, &str)] = &[
    ("attn_q_a", "self_attn.q_a_proj"),
    ("attn_q_a_norm", "self_attn.q_a_layernorm"),
    ("attn_q_b", "self_attn.q_b_proj"),
    ("attn_kv_a_mqa", "self_attn.kv_a_proj_with_mqa"),
    ("attn_kv_a_norm", "self_attn.kv_a_layernorm"),
    ("attn_k_b", "self_attn.k_b_proj"),
    ("attn_v_b", "self_attn.v_b_proj"),
    ("ffn_gate_shexp", "mlp.shared_experts.gate_proj"),
    ("ffn_up_shexp", "mlp.shared_experts.up_proj"),
    ("ffn_down_shexp", "mlp.shared_experts.down_proj"),
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "deepseek_v3",
    compared: &[
        "https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-bf16/tree/189fff27a1dee68473960c3d5bca53e0e07a3191",
        "https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B/tree/99ef74e635fb6bf2509ff52760818ea10e8f72c8",
        "https://huggingface.co/ByteDance-Seed/academic-ds-9B/tree/2a205727f616995ad4aba57806f8e2d0d2f28743",
        "https://huggingface.co/moonshotai/Moonlight-16B-A3B-Instruct/tree/4e735b07a89f73647dfab71ab91b840f362ede5b",
    ],
    build,
    gguf: Some(Names {
        arch: &["deepseek2"],
        parts: PARTS,
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

pub(super) fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    // Layers that guess several tokens at once
    for index in 0..config.guessing {
        let index = config.sizes.layers + index;
        weights.ignore_parts(&[&format!("model.layers.{index}.")]);
    }
    Decoder::build(&config.sizes, weights, |index, layer| {
        let name = format!("{layer}.self_attn");
        // The same can be found from the settings.
        weights.ignore(&format!("{name}.rotary_emb.inv_freq"));
        let attention = LatentAttention::open(weights, &name, config.attention.clone())?;
        let name = format!("{layer}.mlp");
        let has_experts = index >= config.first;
        let experts = &config.experts;
        let feed_forward = Experts::open_some(weights, &name, has_experts, config.inner, experts)?;
        Ok((Box::new(attention), feed_forward))
    })
}
