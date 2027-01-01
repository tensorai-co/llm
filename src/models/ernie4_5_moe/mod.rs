//! ERNIE 4.5 from Baidu, with experts.

mod config;

use self::config::Config;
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
    ("ffn_gate_shexp", "mlp.shared_experts.gate_proj"),
    ("ffn_up_shexp", "mlp.shared_experts.up_proj"),
    ("ffn_down_shexp", "mlp.shared_experts.down_proj"),
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "ernie4_5_moe",
    compared: &[
        "https://huggingface.co/baidu/ERNIE-4.5-21B-A3B-PT/tree/87db95487941cb39592ee0abca3b9155a6d19c5c",
    ],
    build,
    gguf: Some(Names {
        arch: &["ernie4_5-moe"],
        parts: PARTS,
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    weights.rename(&[(".mlp.gate.e_score", ".mlp.moe_statics.e_score")]);
    // Layers that guess several tokens at once
    weights.ignore_parts(&["model.mtp_"]);
    Decoder::build(&config.sizes, weights, |index, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let (has_experts, inner) = (config.has_experts[index], config.inner);
        let name = format!("{name}.mlp");
        let experts = Experts::open_some(weights, &name, has_experts, inner, &config.experts)?;
        Ok((Box::new(attention), experts))
    })
}
