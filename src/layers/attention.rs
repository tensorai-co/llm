use nn::{AttentionOptions, DType, Linear, Pages, RmsNorm, Tensor, attention, mul, sigmoid};

use super::Rope;
use crate::{
    Result,
    config::{Norm, Sizes},
    decoder::{LayerCache, Mixer, Per, Room},
    weights::Weights,
};

/// What differs between models in [`Attention`].
#[derive(Clone)]
pub(crate) struct AttentionConfig {
    pub hidden: usize,
    pub heads: usize,
    pub key_heads: usize,
    pub head_dim: usize,
    pub rope: Rope,
    /// Whether queries, keys and values have a bias
    pub bias: bool,
    /// Whether the last layer has a bias
    pub output_bias: bool,
    /// For normalized queries and keys
    pub norm: Option<Norm>,
    /// Whether each position also decides how much of each result to keep
    pub gated: bool,
    /// How many of the last positions each one sees; the default is all of them
    pub window: Option<usize>,
    /// Whether attention can also go nowhere, with a learned score for each head
    pub sinks: bool,
}

impl AttentionConfig {
    pub fn new(sizes: &Sizes, rope: Rope) -> Self {
        Self {
            hidden: sizes.hidden,
            heads: sizes.heads,
            key_heads: sizes.key_heads,
            head_dim: sizes.head_dim,
            rope,
            bias: false,
            output_bias: false,
            norm: None,
            gated: false,
            window: None,
            sinks: false,
        }
    }
}

/// Attention to earlier positions, with rotary position embeddings.
pub(crate) struct Attention {
    config: AttentionConfig,
    /// Queries, keys and values, next to each other
    input: Linear,
    output: Linear,
    /// For queries and keys
    norms: Option<(RmsNorm, RmsNorm)>,
    sinks: Option<Tensor>,
    dtype: DType,
}

impl Attention {
    pub fn open(weights: &Weights, name: &str, config: AttentionConfig) -> Result<Self> {
        let AttentionConfig {
            hidden, head_dim, ..
        } = config;
        let results = config.heads * head_dim;
        let keys = config.key_heads * head_dim;
        // The gate of each head comes after its query.
        let queries = results * if config.gated { 2 } else { 1 };
        let name = |part: &str| format!("{name}.{part}");
        let inputs = [("q_proj", queries), ("k_proj", keys), ("v_proj", keys)];
        let inputs = inputs.map(|(part, out)| (name(part), out));
        let one = |part, norm| weights.rms_norm(&name(part), head_dim, norm);
        let norms = |norm| -> Result<_> { Ok((one("q_norm", norm)?, one("k_norm", norm)?)) };
        let sinks = || weights.tensor(&name("sinks"), &[config.heads]);
        Ok(Self {
            input: weights.joined(&inputs, hidden, config.bias)?,
            output: weights.linear(&name("o_proj"), hidden, results, config.output_bias)?,
            norms: config.norm.map(norms).transpose()?,
            sinks: config.sinks.then(sinks).transpose()?,
            dtype: weights.dtype(),
            config,
        })
    }
}

impl Mixer for Attention {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        let AttentionConfig {
            heads,
            key_heads,
            head_dim,
            ref rope,
            gated,
            ..
        } = self.config;
        let length = x.shape()[0];
        let queries = heads * if gated { 2 } else { 1 };
        let all = self.input.forward(x)?;
        let all = all.reshape([1, length, queries + 2 * key_heads, head_dim])?;
        let part = |start, count| all.slice(2, start..start + count);

        let mut q = part(0, queries)?;
        let mut gate = None;
        if gated {
            let both = q.reshape([1, length, heads, 2 * head_dim])?;
            q = both.slice(3, 0..head_dim)?;
            gate = Some(sigmoid(&both.slice(3, head_dim..2 * head_dim)?)?);
        }
        let mut k = part(queries, key_heads)?;
        let v = part(queries + key_heads, key_heads)?.transpose(1, 2)?;
        if let Some((q_norm, k_norm)) = &self.norms {
            (q, k) = (q_norm.forward(&q)?, k_norm.forward(&k)?);
        }
        let q = rope.forward(&q.transpose(1, 2)?, pages.positions())?;
        let k = rope.forward(&k.transpose(1, 2)?, pages.positions())?;

        let [keys, values] = &cache.parts;
        keys.index_copy(2, pages.slots(), &k)?;
        values.index_copy(2, pages.slots(), &v)?;
        let mut options = AttentionOptions::new().causal(true).pages(pages.clone());
        options.window = self.config.window;
        options.sink = self.sinks.clone();
        let mut y = attention(&q, keys, values, &options)?.transpose(1, 2)?;
        if let Some(gate) = gate {
            y = mul(&y, &gate)?;
        }
        self.output.forward(&y.reshape([length, heads * head_dim])?)
    }

    fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let AttentionConfig {
            key_heads,
            head_dim,
            ref rope,
            ..
        } = self.config;
        let shape = [1, key_heads, room.positions, head_dim];
        let empty = || Tensor::zeros(shape, self.dtype, rope.device());
        Ok(LayerCache {
            per: Per::Position,
            parts: [empty()?, empty()?],
        })
    }
}
