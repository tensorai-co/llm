//! ZAYA1 from Zyphra.

mod attention;
mod config;
mod experts;

use nn::{DType, RmsNorm, Tensor, add, mul};

use self::{attention::Attention, config::Config, experts::Experts};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{Layer, LayerCache, Room, Step, Sum},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "zaya",
    compared: &[
        "https://huggingface.co/Zyphra/ZAYA1-74B-preview/tree/bc8eb46689f826a195f25878093b6737568a6bc0",
        "https://huggingface.co/Zyphra/ZAYA1-8B/tree/67d34da515b30409ee8daa67c3605c4402d03f6f",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

/// `factor * x + offset`, with learned numbers for each value
struct Scale {
    factor: Tensor,
    offset: Tensor,
}

impl Scale {
    /// The files have an offset for before the factor.
    fn open(weights: &Weights, name: &str, hidden: usize) -> Result<Self> {
        let part = |part| weights.tensor_as(&format!("{name}_{part}"), &[hidden], DType::F32);
        let factor = part("scale")?;
        let offset = mul(&part("bias")?, &factor)?;
        Ok(Self { factor, offset })
    }

    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        add(&mul(&x.cast(DType::F32)?, &self.factor)?, &self.offset)
    }
}

/// Adds what a part gives, after both sides were scaled
struct Join {
    before: Scale,
    /// For what the part gives
    factor: Tensor,
}

impl Join {
    fn open(weights: &Weights, name: &str, hidden: usize) -> Result<Self> {
        let mut before = Scale::open(weights, &format!("{name}.residual"), hidden)?;
        let added = Scale::open(weights, &format!("{name}.hidden_states"), hidden)?;
        // Both offsets can be added at the same time.
        before.offset = add(&before.offset, &added.offset)?;
        let factor = added.factor;
        Ok(Self { before, factor })
    }

    fn forward(&self, x: &Tensor, added: &Tensor) -> nn::Result<Sum> {
        let added = mul(&added.cast(DType::F32)?, &self.factor)?;
        Ok(Sum::new(self.before.forward(x)?, added))
    }
}

/// What goes from layer to layer is always `F32`.
struct Zaya {
    /// For what the first layer gets
    start: Option<Scale>,
    attention_norm: RmsNorm,
    attention: Attention,
    after_attention: Join,
    experts_norm: RmsNorm,
    experts: Experts,
    after_experts: Join,
    /// The type of everything else, and whether the last layer has to go back to it
    dtype: DType,
    is_last: bool,
}

impl Zaya {
    fn open(weights: &Weights, layer: &str, index: usize, config: &Config) -> Result<Self> {
        let hidden = config.sizes.hidden;
        let name = |part: &str| format!("{layer}.{part}");
        let attention = config.attention[index].clone();
        let start = || Scale::open(weights, "model.input_hidden_states", hidden);
        let norm = |part| weights.rms_norm(&name(part), hidden, config.sizes.norm);
        let join = |part| Join::open(weights, &name(part), hidden);
        Ok(Self {
            start: (index == 0).then(start).transpose()?,
            attention_norm: norm("input_layernorm")?,
            attention: Attention::open(weights, &name("self_attn"), attention)?,
            after_attention: join("post_attention_residual_scale")?,
            experts_norm: norm("post_attention_layernorm")?,
            experts: Experts::open(weights, &name("mlp"), index > 0, config)?,
            after_experts: join("post_mlp_residual_scale")?,
            dtype: weights.dtype(),
            is_last: index + 1 == config.sizes.layers,
        })
    }
}

impl Layer for Zaya {
    fn forward(&self, mut x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        if let Some(start) = &self.start {
            x = start.forward(&x.tensor()?)?.into();
        }
        let caches = &step.caches[index];
        let (x, y) = x.normalized(&self.attention_norm)?;
        let y = y.cast(self.dtype)?;
        let y = self.attention.forward(&y, step.pages, caches)?;
        let (x, y) = self
            .after_attention
            .forward(&x, &y)?
            .normalized(&self.experts_norm)?;
        let y = self.experts.forward(&y.cast(self.dtype)?, &step.left)?;
        let x = self.after_experts.forward(&x, &y)?;
        if self.is_last {
            return Ok(x.tensor()?.cast(self.dtype)?.into());
        }
        Ok(x)
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        self.attention.cache(room)
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    Decoder::build_layers(&config.sizes, weights, |index, name| {
        Ok(Box::new(Zaya::open(weights, name, index, &config)?))
    })
}
