//! K2 Horizon from IFM.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::between_any,
    config::Settings,
    decoder::FeedForward,
    layers::{Attention, AttentionConfig, Experts, Gated},
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "k2_horizon",
    compared: &[
        "https://huggingface.co/IFM/K2-Horizon-MoVA-36B-A4B-FP8/tree/870e59892cb5385062af158434b749ce6a839d9f",
        "https://huggingface.co/IFM/K2-Horizon-32B-FP8/tree/77325fe62810ee52cab0f417f6c19cf8002a02be",
        "https://huggingface.co/IFM/K2-Horizon-7B/tree/5f69be4e0de6f98024536b997f19ec19b547d852",
        "https://huggingface.co/IFM/K2-Horizon-3.7B/tree/be17816c7c029f94a87ffd45602019cc1dfc750c",
        "https://huggingface.co/IFM/K2-Horizon-0.9B/tree/d667db32e733f611f7451679bda97bbd1baa710f",
    ],
    build,
    gguf: Some(Names {
        arch: &["k2-horizon"],
        parts: &[
            ("attn_gate", "self_attn.g_proj"),
            ("attn_v_exps", "self_attn.v_experts.{}"),
            ("attn_v_gate", "self_attn.v_router"),
            (
                "attn_v_gate.bias",
                "self_attn.v_router.e_score_correction_bias",
            ),
            ("ffn_gate_shexp", "mlp.shared_experts.gate_proj"),
            ("ffn_up_shexp", "mlp.shared_experts.up_proj"),
            ("ffn_down_shexp", "mlp.shared_experts.down_proj"),
        ],
        is_turned: false,
    }),
    pictures: None,
    format: |tokenizer| between_any(tokenizer, THINK),
};

/// The more effort, the longer is the reasoning. Each one has tokens of its own.
const THINK: &[[&str; 2]] = &[
    ["<ifm|think>", "</ifm|think>"],
    ["<ifm|think_fast>", "</ifm|think_fast>"],
    ["<ifm|think_faster>", "</ifm|think_faster>"],
];

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    if config.experts.is_some() {
        weights.rename(&[
            (".self_attn.g_proj.", ".self_attn.gate_proj."),
            (
                ".self_attn.v_router.e_score_correction_bias",
                ".self_attn.v_router.bias",
            ),
            (".mlp.gate.e_score_correction_bias", ".mlp.gate.bias"),
        ]);
    }
    Decoder::build(&config.sizes, weights, |index, name| {
        let experts = config.experts.as_ref().filter(|experts| experts.has(index));
        let attention = AttentionConfig {
            value_experts: experts.and_then(|experts| experts.values),
            ..config.attention.clone()
        };
        let attention = Attention::open(weights, &format!("{name}.self_attn"), attention)?;
        let mlp = format!("{name}.mlp");
        let feed_forward: Box<dyn FeedForward> = match experts {
            Some(experts) => Box::new(Experts::open(weights, &mlp, &experts.config)?),
            None => Box::new(Gated::open(
                weights,
                &mlp,
                config.sizes.hidden,
                config.inner,
            )?),
        };
        Ok((Box::new(attention), feed_forward))
    })
}
