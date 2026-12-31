use nn::{
    AttentionOptions, DType, Device, Linear, Pages, RmsNorm, Tensor, add, attention, cat, glu,
};

use super::Rope;
use crate::{
    Result,
    config::Norm,
    decoder::{LayerCache, Mixer, Per, Room},
    weights::Weights,
};

/// What differs between models in [`LatentAttention`].
#[derive(Clone)]
pub(crate) struct LatentAttentionConfig {
    pub hidden: usize,
    pub heads: usize,
    /// How many values stand for the keys and values of all heads
    pub compressed: usize,
    /// The same for the queries, if they are compressed, too
    pub compressed_queries: Option<usize>,
    /// The part of each query and key that does not turn with the position
    pub still: usize,
    /// The part that does. All heads have the same one in their keys.
    pub turning: usize,
    /// The size of each value
    pub value: usize,
    /// Whether each head decides how much of its result to keep
    pub has_gates: bool,
    /// For what is compressed
    pub norm: Norm,
    pub rope: Rope,
}

/// Attention that makes the keys and values of all heads from a few values for each
/// position. DeepSeek introduced it.
///
/// A cache with only these few values would be much smaller. But then attention has to
/// work with much larger heads, and `nn` is slow with those.
pub(crate) struct LatentAttention {
    config: LatentAttentionConfig,
    /// The gates, the queries, the compressed values, and the turning part of the keys, next
    /// to each other
    input: Linear,
    /// For compressed queries
    queries: Option<(RmsNorm, Linear)>,
    norm: RmsNorm,
    /// The still part of the key, and the value, for each head
    keys_values: Linear,
    output: Linear,
    device: Device,
    dtype: DType,
}

impl LatentAttention {
    pub fn open(weights: &Weights, name: &str, config: LatentAttentionConfig) -> Result<Self> {
        let LatentAttentionConfig {
            hidden,
            heads,
            compressed,
            still,
            turning,
            value,
            has_gates,
            norm,
            ..
        } = config;
        let name = |part: &str| format!("{name}.{part}");
        let all_queries = heads * (still + turning);
        let (first, queries) = match config.compressed_queries {
            None => ((name("q_proj"), all_queries), None),
            Some(size) => {
                let norm = weights.rms_norm(&name("q_a_layernorm"), size, norm)?;
                let output = weights.linear(&name("q_b_proj"), all_queries, size, false)?;
                ((name("q_a_proj"), size), Some((norm, output)))
            }
        };
        let second = (name("kv_a_proj_with_mqa"), compressed + turning);
        let both = heads * (still + value);
        let keys_values = if weights.is_gguf() {
            // There, the first of two weights has its last dimensions the other way round.
            let keys = weights.tensor(&name("k_b_proj.weight"), &[heads, compressed, still])?;
            let values = weights.tensor(&name("v_b_proj.weight"), &[heads, value, compressed])?;
            let weight = cat(&[&keys.transpose(1, 2)?, &values], 1)?;
            Linear::new(weight.reshape([both, compressed])?, None)
        } else {
            weights.linear(&name("kv_b_proj"), both, compressed, false)?
        };
        let gates = has_gates.then(|| (name("g_proj"), heads));
        let input: Vec<_> = gates.into_iter().chain([first, second]).collect();
        Ok(Self {
            input: weights.joined(&input, hidden, false)?,
            queries,
            norm: weights.rms_norm(&name("kv_a_layernorm"), compressed, norm)?,
            keys_values,
            output: weights.linear(&name("o_proj"), hidden, heads * value, false)?,
            device: weights.device().clone(),
            dtype: weights.dtype(),
            config,
        })
    }
}

impl Mixer for LatentAttention {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        let LatentAttentionConfig {
            heads,
            compressed,
            still,
            turning,
            value,
            has_gates,
            ref rope,
            ..
        } = self.config;
        let (length, whole) = (x.shape()[0], still + turning);
        let all = self.input.forward(x)?;
        let end = all.shape()[1];
        let start = end - compressed - turning;
        let by_head = |x: &Tensor, size| x.reshape([1, length, heads, size])?.transpose(1, 2);

        let gates = if has_gates { heads } else { 0 };
        let mut q = all.slice(1, gates..start)?;
        if let Some((norm, output)) = &self.queries {
            q = output.forward(&norm.forward(&q)?)?;
        }
        let q = by_head(&q, whole)?;
        let turned = rope.forward_queries(&q.slice(3, still..whole)?, pages.positions())?;
        let q = cat(&[&q.slice(3, 0..still)?, &turned], 3)?;

        let both = self.norm.forward(&all.slice(1, start..end - turning)?)?;
        let both = by_head(&self.keys_values.forward(&both)?, still + value)?;
        let k = all.slice(1, end - turning..end)?;
        let k = rope.forward(&k.reshape([1, 1, length, turning])?, pages.positions())?;
        // The same for each head
        let k = add(
            &k,
            &Tensor::zeros([1, heads, 1, 1], self.dtype, &self.device)?,
        )?;
        let k = cat(&[&both.slice(3, 0..still)?, &k], 3)?;
        let v = both.slice(3, still..still + value)?;

        let [keys, values] = &cache.parts;
        keys.index_copy(2, pages.slots(), &k)?;
        values.index_copy(2, pages.slots(), &v)?;
        let mut options = AttentionOptions::new().causal(true).pages(pages.clone());
        options.scale = Some(rope.score_scale() / (whole as f32).sqrt());
        let mut y = attention(&q, keys, values, &options)?.transpose(1, 2)?;
        if has_gates {
            let gates = all.slice(1, 0..heads)?.reshape([1, length, heads, 1])?;
            y = glu(&y, &gates)?;
        }
        self.output.forward(&y.reshape([length, heads * value])?)
    }

    fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let LatentAttentionConfig {
            heads,
            still,
            turning,
            value,
            ..
        } = self.config;
        let empty = |size| {
            let shape = [1, heads, room.positions, size];
            Tensor::zeros(shape, self.dtype, &self.device)
        };
        Ok(LayerCache {
            per: Per::Position,
            parts: [empty(still + turning)?, empty(value)?],
        })
    }
}
