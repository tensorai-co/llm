//! Laguna from Poolside. Most layers see only a part of the earlier positions, and have more
//! heads than the others.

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

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "laguna",
    compared: &[
        "https://huggingface.co/poolside/Laguna-XS.2-FP8/tree/4120e635b8268cef2ef5102b8929cbd0ee6d5ee1",
        "https://huggingface.co/poolside/Laguna-XS-2.1-FP8/tree/3fd8184a5b76f8788b525c1ac6c820f7314c456e",
    ],
    build,
    gguf: Some(Names {
        arch: &["laguna"],
        parts: &[
            ("attn_gate", "self_attn.g_proj"),
            ("exp_probs_b.bias", "mlp.gate.e_score_correction_bias"),
            ("ffn_gate_shexp", "mlp.shared_experts.gate_proj"),
            ("ffn_up_shexp", "mlp.shared_experts.up_proj"),
            ("ffn_down_shexp", "mlp.shared_experts.down_proj"),
        ],
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    weights.rename(&[
        (".mlp.shared_experts.", ".mlp.shared_expert."),
        (".mlp.gate.e_score_", ".mlp.experts.e_score_"),
    ]);
    Decoder::build(&config.sizes, weights, |index, name| {
        let attention = config.attention[index].clone();
        let attention = Attention::open(weights, &format!("{name}.self_attn"), attention)?;
        let name = format!("{name}.mlp");
        let has_experts = config.has_experts[index];
        let experts = &config.experts;
        let feed_forward = Experts::open_some(weights, &name, has_experts, config.inner, experts)?;
        Ok((Box::new(attention), feed_forward))
    })
}
