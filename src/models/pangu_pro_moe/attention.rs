use nn::{AttentionOptions, DType, Device, Linear, Pages, RmsNorm, Tensor, attention};

use crate::{
    Result,
    config::Norm,
    decoder::{LayerCache, Mixer, Per, Room},
    layers::Rope,
    weights::Weights,
};

#[derive(Clone)]
pub(super) struct AttentionConfig {
    pub hidden: usize,
    pub heads: usize,
    pub key_heads: usize,
    /// The size of each query and key
    pub head_dim: usize,
    /// The size of each value
    pub value: usize,
    /// How many learned keys and values come before each text
    pub start: usize,
    /// For keys
    pub norm: Norm,
    /// Turns only the first values of each query and key.
    pub rope: Rope,
}

/// Attention where every text comes after some learned keys and values.
///
/// They are at the first positions of each sequence, where [`Decoder::start`] has tokens for
/// them. What these tokens give in each layer is not used.
///
/// [`Decoder::start`]: crate::Decoder::start
pub(super) struct Attention {
    config: AttentionConfig,
    /// Queries, keys and values, next to each other
    input: Linear,
    key_norm: RmsNorm,
    /// The learned keys and values, as they are in the cache
    start: [Tensor; 2],
    output: Linear,
    device: Device,
    dtype: DType,
}

impl Attention {
    pub fn open(weights: &Weights, name: &str, mut config: AttentionConfig) -> Result<Self> {
        let (device, dtype) = (weights.device().clone(), weights.dtype());
        config.rope = config.rope.to_device(&device)?;
        let AttentionConfig {
            hidden,
            heads,
            key_heads,
            head_dim,
            value,
            start,
            norm,
            ref rope,
        } = config;
        let name = |part: &str| format!("{name}.{part}");
        let all = heads * head_dim + key_heads * (head_dim + value);
        let key_norm = weights.rms_norm(&name("k_layernorm"), head_dim, norm)?;

        let learned =
            |part, size| weights.tensor_as(&name(part), &[start, key_heads, size], DType::F32);
        let keys = learned("param_sink_key", head_dim)?;
        let exact = weights.tensor_as(&name("k_layernorm.weight"), &[head_dim], DType::F32)?;
        let keys = nn::rms_norm(&keys, Some(&exact), norm.eps)?;
        let keys = keys
            .reshape([1, start, key_heads, head_dim])?
            .transpose(1, 2)?;
        // To a query, they look as if they were all at the position where the text begins.
        let begin = Tensor::from_slice(&vec![start as i32; start], [start], &device)?;
        let keys = rope.turn(&keys, &begin)?.cast(dtype)?;
        let values = learned("param_sink_value", value)?.cast(dtype)?;
        let values = values
            .reshape([1, start, key_heads, value])?
            .transpose(1, 2)?;
        Ok(Self {
            input: weights.linear(&name("qkv_proj"), all, hidden, false)?,
            key_norm,
            start: [keys, values],
            output: weights.linear(&name("o_proj"), hidden, heads * value, false)?,
            device,
            dtype,
            config,
        })
    }

    /// Writes the learned keys and values of all sequences that begin in this step.
    fn begin(&self, pages: &Pages, cache: &LayerCache) -> nn::Result<()> {
        let mut row = 0;
        for sequence in pages.sequences() {
            let first = sequence.cached;
            let end = self.config.start.min(first + sequence.new);
            if first < end {
                let slots = pages.slots().slice(0, row..row + end - first)?;
                for (part, learned) in cache.parts.iter().zip(&self.start) {
                    part.index_copy(2, &slots, &learned.slice(2, first..end)?)?;
                }
            }
            row += sequence.new;
        }
        Ok(())
    }
}

impl Mixer for Attention {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        let AttentionConfig {
            heads,
            key_heads,
            head_dim,
            value,
            ref rope,
            ..
        } = self.config;
        let length = x.shape()[0];
        let all = self.input.forward(x)?;
        let mut first = 0;
        let mut part = |heads: usize, size: usize| {
            let part = all.slice(1, first..first + heads * size)?;
            first += heads * size;
            part.reshape([1, length, heads, size])?.transpose(1, 2)
        };
        let q = rope.turn(&part(heads, head_dim)?, pages.positions())?;
        let k = self.key_norm.forward(&part(key_heads, head_dim)?)?;
        let k = rope.turn(&k, pages.positions())?;
        let v = part(key_heads, value)?;

        let [keys, values] = &cache.parts;
        keys.index_copy(2, pages.slots(), &k)?;
        values.index_copy(2, pages.slots(), &v)?;
        self.begin(pages, cache)?;
        let options = AttentionOptions::new().causal(true).pages(pages.clone());
        let y = attention(&q, keys, values, &options)?.transpose(1, 2)?;
        self.output.forward(&y.reshape([length, heads * value])?)
    }

    fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let empty = |size| {
            let shape = [1, self.config.key_heads, room.positions, size];
            Tensor::zeros(shape, self.dtype, &self.device)
        };
        Ok(LayerCache {
            per: Per::Position,
            parts: [empty(self.config.head_dim)?, empty(self.config.value)?],
        })
    }
}
