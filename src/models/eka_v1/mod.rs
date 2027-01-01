//! EKA from Soket AI, which has the layers of Nemotron, but the attention of DeepSeek.

mod config;
mod experts;

use self::{
    config::{Config, Kind},
    experts::NarrowExperts,
};
use super::{
    ModelKind,
    nemotron_h::{Part, Single},
};
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::{LatentAttention, StateSpace},
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "eka_v1",
    compared: &[
        "https://huggingface.co/soketlabs/EKA-1/tree/f343b6eb2a921471ea4af90c1e8946bc6705c7d8",
    ],
    build,
    gguf: Some(Names {
        arch: &["eka"],
        parts: PARTS,
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

/// Parts of a layer in GGUF files and here
const PARTS: &[(&str, &str)] = &[
    ("attn_norm", "norm"),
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
    ("ffn_latent_down", "mlp.fc1_latent_proj"),
    ("ffn_latent_down_norm", "mlp.fc1_latent_norm"),
    ("ffn_latent_up", "mlp.fc2_latent_proj"),
    ("ffn_latent_up_norm", "mlp.fc2_latent_norm"),
    ("ssm_in", "mixer.in_proj"),
    ("ssm_conv1d", "mixer.conv1d"),
    ("ssm_dt.bias", "mixer.dt_bias"),
    ("ssm_a", "mixer.A_log"),
    ("ssm_d", "mixer.D"),
    ("ssm_norm", "mixer.norm"),
    ("ssm_out", "mixer.out_proj"),
];

/// Names here and in the files
const RENAMED: &[(&str, &str)] = &[
    ("model.embed_tokens.", "model.embedding.word_embeddings."),
    ("model.norm.", "model.decoder.final_norm."),
    ("lm_head.", "output_layer."),
    ("model.layers.", "model.decoder.layers."),
    (
        ".self_attn.q_a_proj.",
        ".self_attention.linear_q_down_proj.",
    ),
    (".self_attn.q_a_layernorm.", ".self_attention.q_layernorm."),
    (".self_attn.q_b_proj.", ".self_attention.linear_q_up_proj."),
    (".self_attn.q_proj.", ".self_attention.linear_q_proj."),
    (
        ".self_attn.kv_a_proj_with_mqa.",
        ".self_attention.linear_kv_down_proj.",
    ),
    (
        ".self_attn.kv_a_layernorm.",
        ".self_attention.kv_layernorm.",
    ),
    (
        ".self_attn.kv_b_proj.",
        ".self_attention.linear_kv_up_proj.",
    ),
    (".self_attn.o_proj.", ".self_attention.linear_proj."),
    (".mlp.gate.", ".mlp.router."),
    (".gate_proj.", ".linear_fc1.gate_proj."),
    (".up_proj.", ".linear_fc1.up_proj."),
    (".down_proj.", ".linear_fc2."),
    (
        ".mixer.input_norm.weight",
        ".mixer.in_proj.layer_norm_weight",
    ),
    // The parts of a matrix are named after `weight`.
    (".in_proj.z.weight", ".in_proj.weight.z"),
    (".in_proj.x.weight", ".in_proj.weight.x"),
    (".in_proj.B.weight", ".in_proj.weight.B"),
    (".in_proj.C.weight", ".in_proj.weight.C"),
    (".in_proj.dt.weight", ".in_proj.weight.dt"),
    (".conv1d.x.weight", ".conv1d.weight.x"),
    (".conv1d.B.weight", ".conv1d.weight.B"),
    (".conv1d.C.weight", ".conv1d.weight.C"),
    (".conv1d.x.bias", ".conv1d.bias.x"),
    (".conv1d.B.bias", ".conv1d.bias.B"),
    (".conv1d.C.bias", ".conv1d.bias.C"),
];

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    weights.rename(RENAMED);
    // Layers that guess several tokens at once
    weights.ignore_parts(&["mtp."]);
    let sizes = &config.sizes;
    Decoder::build_layers(sizes, weights, |index, layer| {
        let name = |part: &str| format!("{layer}.{part}");
        let (norm, part) = match config.kinds[index] {
            Kind::Attention => {
                let attention = config.attention.clone();
                let attention = LatentAttention::open(weights, &name("self_attn"), attention)?;
                ("input_layernorm", Part::Mixer(Box::new(attention)))
            }
            Kind::StateSpace => {
                let state_space = config.state_space.clone();
                let state_space = StateSpace::open(weights, &name("mixer"), state_space)?;
                ("mixer.input_norm", Part::Mixer(Box::new(state_space)))
            }
            Kind::Experts => {
                let (experts, narrow) = (&config.experts, config.narrow);
                let experts = NarrowExperts::open(weights, &name("mlp"), experts, narrow, sizes)?;
                ("pre_mlp_layernorm", Part::FeedForward(Box::new(experts)))
            }
        };
        // There, all layers have the same name for it.
        let norm = if weights.is_gguf() { "norm" } else { norm };
        Ok(Box::new(Single {
            norm: weights.rms_norm(&name(norm), sizes.hidden, sizes.norm)?,
            part,
        }))
    })
}
