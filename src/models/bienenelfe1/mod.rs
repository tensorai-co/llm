//! Bienenelfe from Aleph Alpha.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{Common, NormNames},
    layers::{Attention, Experts},
    weights::{Names, Weights},
};

/// Weights here, and in the files
pub(in crate::models) const NAMES: &[(&str, &str)] = &[(
    ".mlp.gate.e_score_correction_bias",
    ".moe.router.expert_bias",
)];

/// Each part has a norm for what it gets, and one for what it gives.
pub(in crate::models) const NORMS: [NormNames; 2] = [
    NormNames {
        before: Some("input_layernorm"),
        after: Some("post_attn_norm"),
    },
    NormNames {
        before: Some("post_attention_layernorm"),
        after: Some("post_ffn_norm"),
    },
];

/// Parts of a layer in GGUF files and here
const PARTS: &[(&str, &str)] = &[
    ("post_attention_norm", "post_attn_norm"),
    ("post_ffw_norm", "post_ffn_norm"),
    ("ffn_gate_shexp", "mlp.shared_experts.gate_proj"),
    ("ffn_up_shexp", "mlp.shared_experts.up_proj"),
    ("ffn_down_shexp", "mlp.shared_experts.down_proj"),
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "bienenelfe1",
    compared: &[
        "https://huggingface.co/Aleph-Alpha/Bienenelfe-Mini/tree/4c0e8a1dcd3dbdf94ae16ec5eebb3cd19d9fc1d5",
    ],
    build,
    gguf: Some(Names {
        arch: &["bienenelfe1"],
        parts: PARTS,
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

pub(in crate::models) fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    let sizes = &config.sizes;
    weights.rename(NAMES);
    Decoder::build_layers(sizes, weights, |index, name| {
        let attention = config.attention[index].clone();
        let attention = Attention::open(weights, &format!("{name}.self_attn"), attention)?;
        let experts = Experts::open(weights, &format!("{name}.mlp"), &config.experts)?;
        let parts = (Box::new(attention) as _, Box::new(experts) as _);
        Ok(Box::new(Common::open(weights, name, sizes, &NORMS, parts)?))
    })
}
