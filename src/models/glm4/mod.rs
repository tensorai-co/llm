//! GLM-4 from Z.ai, in its version of 2025.

mod config;

use self::config::Config;
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{Common, NormNames},
    layers::{Attention, Gated},
    weights::{Names, Weights},
};

/// Each part has a norm for what it gets, and one for what it gives.
const NORMS: [NormNames; 2] = [
    NormNames {
        before: Some("input_layernorm"),
        after: Some("post_self_attn_layernorm"),
    },
    NormNames {
        before: Some("post_attention_layernorm"),
        after: Some("post_mlp_layernorm"),
    },
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "glm4",
    compared: &[
        "https://huggingface.co/zai-org/GLM-4-32B-0414/tree/077b5c2f5c43bd3239fd605a0600229e8facbd4a",
        "https://huggingface.co/zai-org/GLM-4-9B-0414/tree/645b8482494e31b6b752272bf7f7f273ef0f3caf",
    ],
    build,
    gguf: Some(Names {
        arch: &["glm4"],
        parts: &[
            ("ffn_up", "mlp.gate_up_proj"),
            ("post_attention_norm", "post_self_attn_layernorm"),
            ("post_ffw_norm", "post_mlp_layernorm"),
        ],
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    let sizes = &config.sizes;
    Decoder::build_layers(sizes, weights, |_, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let part = |part| format!("{name}.mlp.{part}_proj");
        let (gate_up, down) = (part("gate_up"), part("down"));
        let gated = [&*gate_up, &*down];
        let gated = Gated::open_joined(weights, gated, sizes.hidden, config.inner)?;
        let parts = (Box::new(attention) as _, Box::new(gated) as _);
        Ok(Box::new(Common::open(weights, name, sizes, &NORMS, parts)?))
    })
}
