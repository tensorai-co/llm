//! Trinity from Arcee AI.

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

/// Each part of a layer has a norm before and one after it.
const NORMS: [NormNames; 2] = [
    NormNames {
        before: Some("input_layernorm"),
        after: Some("post_attention_layernorm"),
    },
    NormNames {
        before: Some("pre_mlp_layernorm"),
        after: Some("post_mlp_layernorm"),
    },
];

/// Parts of a layer in GGUF files and here
const PARTS: &[(&str, &str)] = &[
    ("attn_gate", "self_attn.g_proj"),
    ("post_attention_norm", "post_attention_layernorm"),
    ("ffn_norm", "pre_mlp_layernorm"),
    ("post_ffw_norm", "post_mlp_layernorm"),
    ("ffn_gate_shexp", "mlp.shared_experts.gate_proj"),
    ("ffn_up_shexp", "mlp.shared_experts.up_proj"),
    ("ffn_down_shexp", "mlp.shared_experts.down_proj"),
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "afmoe",
    compared: &[
        "https://huggingface.co/arcee-ai/Trinity-Mini/tree/e7fa016763d03089ab547c9ee19044980073669b",
        "https://huggingface.co/arcee-ai/Trinity-Nano-Preview/tree/e2ef4a3bebfb265283736454a24c8fb07cd30e75",
    ],
    build,
    gguf: Some(Names {
        arch: &["afmoe"],
        parts: PARTS,
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    weights.rename(&[
        (".self_attn.g_proj.", ".self_attn.gate_proj."),
        (".mlp.gate.weight", ".mlp.router.gate.weight"),
        (".mlp.gate.e_score_correction_bias", ".mlp.expert_bias"),
    ]);
    let sizes = &config.sizes;
    Decoder::build_layers(sizes, weights, |index, layer| {
        let attention = config.attention[index].clone();
        let attention = Attention::open(weights, &format!("{layer}.self_attn"), attention)?;
        let name = format!("{layer}.mlp");
        let has_experts = index >= config.first;
        let experts = &config.experts;
        let feed_forward = Experts::open_some(weights, &name, has_experts, config.inner, experts)?;
        let parts = (Box::new(attention) as _, feed_forward);
        Ok(Box::new(Common::open(
            weights, layer, sizes, &NORMS, parts,
        )?))
    })
}
