//! Hunyuan from Tencent, with experts. Everything else is the same as without them.

mod config;

use self::config::Config;
use super::{ModelKind, hunyuan_v1_dense};
use crate::{
    Decoder, Result,
    config::Settings,
    layers::{Attention, Experts},
    weights::{Names, Weights},
};

/// Weights here, and in the files
const NAMES: &[(&str, &str)] = &[
    (".mlp.gate.", ".mlp.gate.wg."),
    (".shared_experts.", ".shared_mlp."),
];

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "hunyuan_v1_moe",
    compared: &[
        "https://huggingface.co/tencent/Hunyuan-A13B-Instruct-FP8/tree/b56026567708b2b41e62c5d595c6f10a51640820",
    ],
    build,
    gguf: Some(Names {
        arch: &["hunyuan-moe"],
        parts: &[
            ("ffn_gate_shexp", "mlp.shared_experts.gate_proj"),
            ("ffn_up_shexp", "mlp.shared_experts.up_proj"),
            ("ffn_down_shexp", "mlp.shared_experts.down_proj"),
        ],
        is_turned: false,
    }),
    pictures: None,
    format: hunyuan_v1_dense::format,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let Config { plain, experts } = Config::read(settings, weights.device())?;
    weights.rename(hunyuan_v1_dense::NAMES);
    weights.rename(NAMES);
    Decoder::build(&plain.sizes, weights, |_, name| {
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, plain.attention.clone())?;
        let experts = Experts::open(weights, &format!("{name}.mlp"), &experts)?;
        Ok((Box::new(attention), Box::new(experts)))
    })
}
