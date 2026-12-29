use nn::{AttentionOptions, DType, Linear, Pages, RmsNorm, Tensor, attention};

use super::Rope;
use crate::{
    Result,
    config::Sizes,
    decoder::{LayerCache, Mixer},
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
    /// Whether all four linear layers have a bias
    pub bias: bool,
    /// For normalized queries and keys
    pub norm_eps: Option<f32>,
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
            norm_eps: None,
            window: None,
            sinks: false,
        }
    }
}

/// Attention to earlier positions, with rotary position embeddings.
pub(crate) struct Attention {
    config: AttentionConfig,
    query: Linear,
    key: Linear,
    value: Linear,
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
        let queries = config.heads * head_dim;
        let keys = config.key_heads * head_dim;
        let name = |part: &str| format!("{name}.{part}");
        let linear = |part, out, r#in| weights.linear(&name(part), out, r#in, config.bias);
        let norm = |part, eps| weights.rms_norm(&name(part), head_dim, eps);
        let norms = |eps| -> Result<_> { Ok((norm("q_norm", eps)?, norm("k_norm", eps)?)) };
        let sinks = || weights.tensor(&name("sinks"), &[config.heads]);
        Ok(Self {
            query: linear("q_proj", queries, hidden)?,
            key: linear("k_proj", keys, hidden)?,
            value: linear("v_proj", keys, hidden)?,
            output: linear("o_proj", hidden, queries)?,
            norms: config.norm_eps.map(norms).transpose()?,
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
            ..
        } = self.config;
        let length = x.shape()[0];
        let split = |x: Tensor, heads| x.reshape([1, length, heads, head_dim]);

        let mut q = split(self.query.forward(x)?, heads)?;
        let mut k = split(self.key.forward(x)?, key_heads)?;
        let v = split(self.value.forward(x)?, key_heads)?.transpose(1, 2)?;
        if let Some((q_norm, k_norm)) = &self.norms {
            (q, k) = (q_norm.forward(&q)?, k_norm.forward(&k)?);
        }
        let q = rope.forward(&q.transpose(1, 2)?, pages.positions())?;
        let k = rope.forward(&k.transpose(1, 2)?, pages.positions())?;

        cache.keys.index_copy(2, pages.slots(), &k)?;
        cache.values.index_copy(2, pages.slots(), &v)?;
        let mut options = AttentionOptions::new().causal(true).pages(pages.clone());
        options.window = self.config.window;
        options.sink = self.sinks.clone();
        let y = attention(&q, &cache.keys, &cache.values, &options)?;

        self.output
            .forward(&y.transpose(1, 2)?.reshape([length, heads * head_dim])?)
    }

    fn cache(&self, positions: usize) -> nn::Result<LayerCache> {
        let AttentionConfig {
            key_heads,
            head_dim,
            ref rope,
            ..
        } = self.config;
        let empty = || {
            Tensor::zeros(
                [1, key_heads, positions, head_dim],
                self.dtype,
                rope.device(),
            )
        };
        Ok(LayerCache {
            keys: empty()?,
            values: empty()?,
        })
    }
}
