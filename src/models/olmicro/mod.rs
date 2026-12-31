//! Small base models from Ai2. Most layers have linear attention.

mod config;

use nn::RmsNorm;

use self::config::Config;
use super::{ModelKind, gemma3::NORMS};
use crate::{
    Decoder, Error, Result,
    chat::think,
    config::{Norm, Settings},
    decoder::{Common, Layer, LayerCache, Mixer, Room, Step, Sum},
    layers::{Attention, Gated, GatedDelta},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "olmicro",
    compared: &[
        "https://huggingface.co/allenai/olmicro-810m-base/tree/20b0f7e2f60945e1c301a59587f093e934395854",
        "https://huggingface.co/allenai/olmicro-450m-base/tree/24b0186980af347b9bad0ffc5b43363fef50892b",
        "https://huggingface.co/allenai/olmicro-275m-base/tree/04437a6ce781aa9fbd3063f74d372cf7e1999c06",
        "https://huggingface.co/allenai/olmicro-2.7b-base/tree/7a7826f1f95306b8e8f11da69a4ae6905dceab89",
        "https://huggingface.co/allenai/olmicro-1.4b-base/tree/fa0993b51e6b1d0152332f4988edb7ddf9c66aeb",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

/// The first layer, which gets the embedding after a norm.
struct First {
    norm: RmsNorm,
    layer: Common,
}

impl Layer for First {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let x = self.norm.forward(&x.tensor()?)?;
        self.layer.forward(x.into(), index, step)
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        self.layer.cache(room)
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings)?;
    let sizes = &config.sizes;
    if config.has_attention.len() != sizes.layers {
        return Err(Error::Config("`layer_types` is missing".into()));
    }
    weights.rename(&[
        (".linear_attn.out_proj.", ".linear_attn.o_proj."),
        (".linear_attn.norm.", ".linear_attn.o_norm."),
        (".self_attn.g_proj.", ".self_attn.attn_gate."),
        (".pre_feedforward_layernorm.", ".ffn_layernorm."),
    ]);
    Decoder::build_layers(sizes, weights, |index, name| {
        let mixer: Box<dyn Mixer> = if config.has_attention[index] {
            let name = format!("{name}.self_attn");
            Box::new(Attention::open(weights, &name, config.attention.clone())?)
        } else {
            let name = format!("{name}.linear_attn");
            let gated_delta = config.gated_delta.clone();
            Box::new(GatedDelta::open(weights, &name, gated_delta)?)
        };
        let gated = Gated::open(weights, &format!("{name}.mlp"), sizes.hidden, config.inner)?;
        let layer = Common::open(weights, name, sizes, &NORMS, (mixer, Box::new(gated)))?;
        if index > 0 {
            return Ok(Box::new(layer));
        }
        let norm = Norm {
            eps: config.eps,
            ..sizes.norm
        };
        let norm = weights.rms_norm("model.embed_norm", sizes.hidden, norm)?;
        Ok(Box::new(First { norm, layer }))
    })
}
