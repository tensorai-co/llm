use nn::{
    AttentionOptions, DType, Device, Linear, Pages, RmsNorm, Tensor, add, attention, cat, glu,
};

use super::{Gates, Rope};
use crate::{
    Result,
    config::Norm,
    decoder::{AnyNorm, LayerCache, Mixer, Per, Room, times},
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
    /// Whether each head, or each value of it, decides how much of its result to keep.
    /// [`Gates::Queries`] is not possible here.
    pub gates: Option<Gates>,
    /// For what is compressed
    pub norm: Norm,
    /// Multiply the compressed queries, and the compressed keys and values, after the norm
    pub factors: [f32; 2],
    /// Whether the queries have a row of their own, and each part of a query or key has a norm.
    /// No model here has only one of both.
    pub apart: bool,
    /// Without it, nothing turns.
    pub rope: Option<Rope>,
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
    /// The gates, if they are not in `input`
    gate: Option<Linear>,
    /// Makes the last two of them, if they have a row of their own
    other_input: Option<Linear>,
    /// For the still and the turning part of queries, and then of keys
    norms: Option<[RmsNorm; 4]>,
    /// For compressed queries
    queries: Option<(AnyNorm, Linear)>,
    norm: AnyNorm,
    /// The still part of the key, and the value, for each head
    keys_values: Linear,
    output: Linear,
    device: Device,
    dtype: DType,
}

impl LatentAttention {
    pub fn open(weights: &Weights, name: &str, mut config: LatentAttentionConfig) -> Result<Self> {
        let rope = config.rope.take();
        let rope = rope.map(|rope| rope.to_device(weights.device()));
        config.rope = rope.transpose()?;
        let LatentAttentionConfig {
            hidden,
            heads,
            compressed,
            still,
            turning,
            value,
            gates,
            norm,
            ..
        } = config;
        let name = |part: &str| format!("{name}.{part}");
        let all_queries = heads * (still + turning);
        let (first, queries) = match config.compressed_queries {
            None => ((name("q_proj"), all_queries), None),
            Some(size) => {
                let norm = weights.norm(&name("q_a_layernorm"), size, norm)?;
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
        let size = if gates == Some(Gates::Heads) {
            1
        } else {
            value
        };
        let first_gates = gates.map(|_| (name("g_proj"), heads * size));
        let mut input: Vec<_> = first_gates.into_iter().chain([first]).collect();
        let (mut other_input, mut norms) = (None, None);
        if config.apart {
            other_input = Some(weights.linear(&second.0, second.1, hidden, false)?);
            let norm = Norm {
                offset: 0.0,
                ..norm
            };
            let norm = |part, size| weights.rms_norm(&name(part), size, norm);
            norms = Some([
                norm("q_content_norm", still)?,
                norm("q_pos_norm", turning)?,
                norm("k_content_norm", still)?,
                norm("k_pos_norm", turning)?,
            ]);
        } else {
            input.push(second);
        }
        // The gates are small, so they may have more bits than the rest.
        let mut gate = None;
        let mut joined = &input[..];
        if let (true, Some(((name, size), others))) = (gates.is_some(), input.split_first())
            && !weights.can_join(&input)
        {
            gate = Some(weights.linear(name, *size, hidden, false)?);
            joined = others;
        }
        Ok(Self {
            input: weights.joined(joined, hidden, false)?,
            gate,
            other_input,
            norms,
            queries,
            norm: weights.norm(&name("kv_a_layernorm"), compressed, norm)?,
            keys_values,
            output: weights.linear(&name("o_proj"), hidden, heads * value, false)?,
            device: weights.device().clone(),
            dtype: weights.dtype(),
            config,
        })
    }
}

impl LatentAttention {
    /// The same as [`Mixer::forward`]. `other` makes the keys and values, if they have a row of
    /// their own.
    pub fn forward_both(
        &self,
        x: &Tensor,
        other: &Tensor,
        pages: &Pages,
        cache: &LayerCache,
    ) -> nn::Result<Tensor> {
        let LatentAttentionConfig {
            heads,
            compressed,
            still,
            turning,
            value,
            gates,
            factors,
            ref rope,
            ..
        } = self.config;
        let (length, whole) = (x.shape()[0], still + turning);
        let all = self.input.forward(x)?;
        let (start, pair) = match &self.other_input {
            Some(input) => (all.shape()[1], input.forward(other)?),
            None => {
                let end = all.shape()[1];
                let start = end - compressed - turning;
                (start, all.slice(1, start..end)?)
            }
        };
        let normed = |which: usize, x: Tensor| match &self.norms {
            Some(norms) => norms[which].forward(&x),
            None => Ok(x),
        };
        let by_head = |x: &Tensor, size| x.reshape([1, length, heads, size])?.transpose(1, 2);

        let for_gates = match gates {
            Some(Gates::Heads) => 1,
            Some(_) => value,
            None => 0,
        };
        let (given, skipped) = match &self.gate {
            Some(gate) => (Some(gate.forward(x)?), 0),
            None => (None, heads * for_gates),
        };
        let mut q = all.slice(1, skipped..start)?;
        if let Some((norm, output)) = &self.queries {
            q = output.forward(&times(norm.forward(&q)?, factors[0])?)?;
        }
        let mut q = by_head(&q, whole)?;
        if rope.is_some() || self.norms.is_some() {
            let mut turned = normed(1, q.slice(3, still..whole)?)?;
            if let Some(rope) = rope {
                turned = rope.forward_queries(&turned, pages.positions())?;
            }
            q = cat(&[&normed(0, q.slice(3, 0..still)?)?, &turned], 3)?;
        }

        let both = self.norm.forward(&pair.slice(1, 0..compressed)?)?;
        let both = times(both, factors[1])?;
        let both = by_head(&self.keys_values.forward(&both)?, still + value)?;
        let k = pair.slice(1, compressed..compressed + turning)?;
        let mut k = normed(3, k.reshape([1, 1, length, turning])?)?;
        if let Some(rope) = rope {
            k = rope.forward(&k, pages.positions())?;
        }
        // The same for each head
        let k = add(
            &k,
            &Tensor::zeros([1, heads, 1, 1], self.dtype, &self.device)?,
        )?;
        let k = cat(&[&normed(2, both.slice(3, 0..still)?)?, &k], 3)?;
        let v = both.slice(3, still..still + value)?;

        let [keys, values] = &cache.parts;
        keys.index_copy(2, pages.slots(), &k)?;
        values.index_copy(2, pages.slots(), &v)?;
        let mut options = AttentionOptions::new().causal(true).pages(pages.clone());
        let scale = rope.as_ref().map_or(1.0, Rope::score_scale);
        options.scale = Some(scale / (whole as f32).sqrt());
        let mut y = attention(&q, keys, values, &options)?.transpose(1, 2)?;
        if for_gates > 0 {
            let gates = match given {
                Some(gates) => gates,
                None => all.slice(1, 0..skipped)?,
            };
            y = glu(&y, &gates.reshape([1, length, heads, for_gates])?)?;
        }
        self.output.forward(&y.reshape([length, heads * value])?)
    }
}

impl Mixer for LatentAttention {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        self.forward_both(x, x, pages, cache)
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
