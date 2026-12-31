//! Ling 3 from Ant Group. Most layers use linear attention.

mod config;
mod delta_attention;

use self::{config::Config, delta_attention::DeltaAttention};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::Mixer,
    layers::{Experts, LatentAttention},
    weights::{Names, Weights},
};

/// Parts of a layer in GGUF files and here
const PARTS: &[(&str, &str)] = &[
    ("attn_gate", "self_attn.g_proj"),
    ("attn_q_a", "self_attn.q_a_proj"),
    ("attn_q_a_norm", "self_attn.q_a_layernorm"),
    ("attn_q_b", "self_attn.q_b_proj"),
    ("attn_kv_a_mqa", "self_attn.kv_a_proj_with_mqa"),
    ("attn_kv_a_norm", "self_attn.kv_a_layernorm"),
    ("attn_k_b", "self_attn.k_b_proj"),
    ("attn_v_b", "self_attn.v_b_proj"),
    ("ssm_g_a", "self_attn.g_proj"),
    ("ssm_f_a", "self_attn.f_proj"),
    ("ssm_beta", "self_attn.b_proj"),
    ("ssm_conv1d_q", "self_attn.q_conv1d"),
    ("ssm_conv1d_k", "self_attn.k_conv1d"),
    ("ssm_conv1d_v", "self_attn.v_conv1d"),
    ("ssm_dt.bias", "self_attn.dt_bias"),
    ("ssm_a", "self_attn.A_log"),
    ("ssm_norm", "self_attn.o_norm"),
    ("ffn_gate_shexp", "mlp.shared_experts.gate_proj"),
    ("ffn_up_shexp", "mlp.shared_experts.up_proj"),
    ("ffn_down_shexp", "mlp.shared_experts.down_proj"),
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "bailing_hybrid",
    compared: &[
        "https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481",
    ],
    build,
    gguf: Some(Names {
        arch: &["bailingmoe3"],
        parts: PARTS,
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    weights.rename(&[
        ("model.embed_tokens.", "model.word_embeddings."),
        (".self_attn.o_proj.", ".attention.dense."),
        (".self_attn.", ".attention."),
        (".linear_attn.", ".attention."),
        (".gate.e_score_correction_bias", ".gate.expert_bias"),
    ]);
    Decoder::build(&config.sizes, weights, |index, layer| {
        let mixer: Box<dyn Mixer> = if (index + 1).is_multiple_of(config.group) {
            let name = format!("{layer}.self_attn");
            Box::new(LatentAttention::open(
                weights,
                &name,
                config.attention.clone(),
            )?)
        } else {
            // The last layer has another name in the original files.
            let name = if weights.is_gguf() {
                "self_attn"
            } else {
                "linear_attn"
            };
            let name = format!("{layer}.{name}");
            Box::new(DeltaAttention::open(weights, &name, config.linear)?)
        };
        let name = format!("{layer}.mlp");
        let has_experts = index >= config.first;
        let experts = &config.experts;
        let feed_forward = Experts::open_some(weights, &name, has_experts, config.inner, experts)?;
        Ok((mixer, feed_forward))
    })
}
