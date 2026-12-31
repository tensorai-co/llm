//! PLaMo 3 from Preferred Networks and NICT. Most layers see only a part of the earlier
//! positions.

mod config;

use self::config::Config;
use super::{ModelKind, plamo2};
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::Attention,
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "plamo3",
    compared: &[
        "https://huggingface.co/mmnga-o/plamo-3-nict-8b-base-gguf/blob/e4b163b3a62041244c1e27f842a665fcafece191/plamo-3-nict-8b-base-Q8_0.gguf",
    ],
    build,
    gguf: Some(Names {
        arch: &["plamo3"],
        parts: &[
            ("attn_norm", "pre_mixer_norm"),
            ("attn_qkv", "self_attn.qkv_proj"),
            ("post_attention_norm", "post_mixer_norm.weight"),
            ("ffn_norm", "pre_mlp_norm"),
            ("ffn_up", "mlp.gate_up_proj"),
            ("post_ffw_norm", "post_mlp_norm.weight"),
        ],
        is_turned: false,
    }),
    pictures: None,
    format: think,
};

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    weights.rename(plamo2::RENAMED);
    let sizes = &config.sizes;
    Decoder::build_layers(sizes, weights, |index, name| {
        let attention = config.attention[index].clone();
        let attention = Attention::open(weights, &format!("{name}.self_attn"), attention)?;
        plamo2::layer(weights, name, sizes, config.inner, Box::new(attention))
    })
}
