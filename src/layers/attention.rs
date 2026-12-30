use nn::{
    AttentionOptions, DType, Device, Linear, NewHeads, Pages, RmsNorm, Tensor, attention, glu,
    store_heads,
};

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
    /// Without it, the layer does not know where each position is.
    pub rope: Option<Rope>,
    /// Whether queries, keys and values have a bias
    pub bias: bool,
    /// Whether the last layer has a bias
    pub output_bias: bool,
    /// For normalized queries and keys
    pub norm: Option<Norm>,
    /// Whether that is over all heads together, and not over each one
    pub joint_norm: bool,
    /// Whether each position also decides how much of each result to keep
    pub gated: bool,
    /// The same with one number for each head, from a layer of its own
    pub gated_heads: bool,
    /// How many of the last positions each one sees; the default is all of them
    pub window: Option<usize>,
    /// Multiplies the product of queries and keys. The default depends on the size of
    /// a head.
    pub scale: Option<f32>,
    /// Whether attention can also go nowhere, with a learned score for each head
    pub sinks: bool,
}

impl AttentionConfig {
    pub fn new(sizes: &Sizes, rope: impl Into<Option<Rope>>) -> Self {
        Self {
            hidden: sizes.hidden,
            heads: sizes.heads,
            key_heads: sizes.key_heads,
            head_dim: sizes.head_dim,
            rope: rope.into(),
            bias: false,
            output_bias: false,
            norm: None,
            joint_norm: false,
            gated: false,
            gated_heads: false,
            window: None,
            scale: None,
            sinks: false,
        }
    }
}

/// Attention to earlier positions, with rotary position embeddings.
pub(crate) struct Attention {
    config: AttentionConfig,
    /// Queries, keys, values and gates, next to each other
    input: Linear,
    output: Linear,
    /// For queries and keys
    norms: Option<(RmsNorm, RmsNorm)>,
    sinks: Option<Tensor>,
    device: Device,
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
        let mut inputs = vec![("q_proj", queries), ("k_proj", keys), ("v_proj", keys)];
        if config.gated_heads {
            inputs.push(("g_proj", config.heads));
        }
        let inputs: Vec<_> = inputs
            .iter()
            .map(|&(part, out)| (name(part), out))
            .collect();
        let one = |part, heads, norm| {
            let heads = if config.joint_norm { heads } else { 1 };
            weights.rms_norm(&name(part), heads * head_dim, norm)
        };
        let norms = |norm| -> Result<_> {
            let q = one("q_norm", config.heads, norm)?;
            Ok((q, one("k_norm", config.key_heads, norm)?))
        };
        let sinks = || weights.tensor(&name("sinks"), &[config.heads]);
        Ok(Self {
            input: weights.joined(&inputs, hidden, config.bias)?,
            output: weights.linear(&name("o_proj"), hidden, results, config.output_bias)?,
            norms: config.norm.map(norms).transpose()?,
            sinks: config.sinks.then(sinks).transpose()?,
            device: weights.device().clone(),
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
            gated,
            ..
        } = self.config;
        let length = x.shape()[0];
        let queries = heads * if gated { 2 } else { 1 };
        let mut all = self.input.forward(x)?;
        let mut gate = None;
        if self.config.gated_heads {
            let size = (queries + 2 * key_heads) * head_dim;
            let heads = all.slice(1, size..size + heads)?;
            gate = Some(heads.reshape([1, length, heads.shape()[1], 1])?);
            all = all.slice(1, 0..size)?;
        }
        let all = all.reshape([1, length, queries + 2 * key_heads, head_dim])?;
        let part = |start, count| all.slice(2, start..start + count);

        let mut q = part(0, queries)?;
        if gated {
            let both = q.reshape([1, length, heads, 2 * head_dim])?;
            q = both.slice(3, 0..head_dim)?;
            gate = Some(both.slice(3, head_dim..2 * head_dim)?);
        }
        let mut k = part(queries, key_heads)?;
        let v = part(queries + key_heads, key_heads)?.transpose(1, 2)?;
        let mut norms = self.norms.as_ref();
        if self.config.joint_norm
            && let Some((q_norm, k_norm)) = norms.take()
        {
            let run = |norm: &RmsNorm, x: &Tensor, heads| {
                let all = norm.forward(&x.reshape([1, length, heads * head_dim])?)?;
                all.reshape([1, length, heads, head_dim])
            };
            (q, k) = (run(q_norm, &q, heads)?, run(k_norm, &k, key_heads)?);
        }
        (q, k) = (q.transpose(1, 2)?, k.transpose(1, 2)?);

        let [keys, values] = &cache.parts;
        let (rope, positions) = (self.config.rope.as_ref(), pages.positions());
        if let Some(frequencies) = rope.and_then(Rope::plain) {
            let new = NewHeads {
                query: &q,
                key: &k,
                value: &v,
                norms: norms.map(|(q_norm, k_norm)| (q_norm, k_norm)),
                positions,
                frequencies,
                slots: pages.slots(),
            };
            q = store_heads(new, keys, values)?;
        } else {
            if let Some((q_norm, k_norm)) = norms {
                (q, k) = (q_norm.forward(&q)?, k_norm.forward(&k)?);
            }
            if let Some(rope) = rope {
                q = rope.turn_queries(&q, positions)?;
                k = rope.turn(&k, positions)?;
            }
            keys.index_copy(2, pages.slots(), &k)?;
            values.index_copy(2, pages.slots(), &v)?;
        }
        let mut scale = self.config.scale;
        // Scaling the products takes no extra time.
        if let Some(rope) = rope.filter(|rope| rope.scale() != 1.0) {
            let before = scale.unwrap_or(1.0 / (head_dim as f32).sqrt());
            scale = Some(before * rope.scale() * rope.scale());
        }
        let mut options = AttentionOptions::new().causal(true).pages(pages.clone());
        options.window = self.config.window;
        options.scale = scale;
        options.sink = self.sinks.clone();
        let mut y = attention(&q, keys, values, &options)?.transpose(1, 2)?;
        if let Some(gate) = gate {
            y = glu(&y, &gate)?;
        }
        self.output.forward(&y.reshape([length, heads * head_dim])?)
    }

    fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let AttentionConfig {
            key_heads,
            head_dim,
            ..
        } = self.config;
        let shape = [1, key_heads, room.positions, head_dim];
        let empty = || Tensor::zeros(shape, self.dtype, &self.device);
        Ok(LayerCache {
            per: Per::Position,
            parts: [empty()?, empty()?],
        })
    }
}
