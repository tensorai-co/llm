//! Jamba from AI21, where most layers are state space models as in the first Mamba. The larger
//! models also have experts in some layers.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{FeedForward, Mixer},
    layers::{Attention, AttentionConfig, Experts, Gated, StateSpaceEach},
    weights::{Names, Weights},
};

/// Parts of a layer in GGUF files and here
const PARTS: &[(&str, &str)] = &[
    ("ssm_in", "mamba.in_proj"),
    ("ssm_conv1d", "mamba.conv1d"),
    ("ssm_x", "mamba.x_proj"),
    ("ssm_dt", "mamba.dt_proj"),
    ("ssm_a", "mamba.A_log"),
    ("ssm_d", "mamba.D"),
    ("ssm_dt_norm", "mamba.dt_layernorm"),
    ("ssm_b_norm", "mamba.b_layernorm"),
    ("ssm_c_norm", "mamba.c_layernorm"),
    ("ssm_out", "mamba.out_proj"),
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "jamba",
    compared: &[
        "https://huggingface.co/ai21labs/AI21-Jamba2-Mini-FP8/tree/df29783883ef31ab1b23aa541919e643834b7a4a",
        "https://huggingface.co/ai21labs/AI21-Jamba2-3B/tree/525c6c8e1d9f5bddedfbdc1dbb0ade2df84230c9",
        "https://huggingface.co/ai21labs/AI21-Jamba-Reasoning-3B/tree/7524370414253301341370beba35e3d549cbf5f3",
    ],
    build,
    gguf: Some(Names {
        arch: &["jamba"],
        parts: PARTS,
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings)?;
    let sizes = &config.sizes;
    weights.rename(&[
        ("model.norm.", "model.final_layernorm."),
        (".post_attention_layernorm.", ".pre_ff_layernorm."),
        (".mlp.gate.", ".feed_forward.router."),
        (".mlp.", ".feed_forward."),
    ]);
    Decoder::build(sizes, weights, |index, name| {
        let mixer: Box<dyn Mixer> = if config.has_attention(index) {
            let name = format!("{name}.self_attn");
            let attention = AttentionConfig::new(sizes, None);
            Box::new(Attention::open(weights, &name, attention)?)
        } else {
            let name = format!("{name}.mamba");
            let state_space = config.state_space.clone();
            Box::new(StateSpaceEach::open(weights, &name, state_space)?)
        };
        let name = format!("{name}.mlp");
        let feed_forward: Box<dyn FeedForward> = match config.experts(index) {
            Some(experts) => Box::new(Experts::open(weights, &name, experts)?),
            None => Box::new(Gated::open(weights, &name, sizes.hidden, config.inner)?),
        };
        Ok((mixer, feed_forward))
    })
}
