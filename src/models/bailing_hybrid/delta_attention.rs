use nn::{
    DType, Device, Linear, Pages, RmsNorm, Tensor, add, affine, causal_conv1d_silu, exp,
    gated_delta, glu, mul, sigmoid,
};

use crate::{
    Result,
    config::Norm,
    decoder::{LayerCache, Mixer, Per, Room},
    weights::Weights,
};

#[derive(Clone, Copy)]
pub(super) struct DeltaConfig {
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    /// How many positions the convolution sees
    pub window: usize,
    /// The logarithm of what is left of a value that fades as fast as possible
    pub fastest: f32,
    /// For the results
    pub eps: f32,
}

/// Kimi Delta Attention: linear attention as in [`gated_delta`], where each value of a key
/// fades at its own speed.
pub(super) struct DeltaAttention {
    config: DeltaConfig,
    /// Queries, keys, values, gates, how fast each value fades, and how fast each head
    /// learns, next to each other
    input: Linear,
    /// How fast each head learns, if it is not a part of `input`
    learning: Option<Linear>,
    /// `[window, channels]`, for queries, keys and values
    mixing: Tensor,
    /// Added to how fast each value fades
    bias: Tensor,
    /// Multiplied with that, for each head
    scale: Tensor,
    norm: RmsNorm,
    output: Linear,
    device: Device,
    dtype: DType,
}

impl DeltaAttention {
    pub fn open(weights: &Weights, name: &str, config: DeltaConfig) -> Result<Self> {
        let DeltaConfig {
            hidden,
            heads,
            head_dim,
            ..
        } = config;
        let all = heads * head_dim;
        let name = |part: &str| format!("{name}.{part}");
        let layer = |part: &str, out| (name(&format!("{part}_proj")), out);
        let input = [
            layer("q", all),
            layer("k", all),
            layer("v", all),
            layer("g", all),
            layer("f", all),
            layer("b", heads),
        ];
        // FP8 files have plain values only for the last one.
        let (input, learning) = if weights.can_join(&input) {
            (weights.joined(&input, hidden, false)?, None)
        } else {
            let learning = weights.joined(&input[5..], hidden, false)?;
            (weights.joined(&input[..5], hidden, false)?, Some(learning))
        };
        let mixing = ["q", "k", "v"].map(|part| (name(&format!("{part}_conv1d")), all));
        // Small changes add up from step to step, so these are exact.
        let exact = |part, count| weights.tensor_as(&name(part), &[count], DType::F32);
        let bias = exact("dt_bias", all)?.reshape([1, heads, head_dim])?;
        let scale = exact("A_log", heads)?;
        // GGUF files have the scale itself.
        let scale = if weights.is_gguf() {
            scale
        } else {
            exp(&scale)?
        };
        let scale = scale.reshape([1, heads, 1])?;
        let norm = Norm {
            eps: config.eps,
            from_one: false,
            centered: false,
            unit: false,
        };
        Ok(Self {
            input,
            learning,
            mixing: weights.convolution(&mixing, config.window)?,
            bias,
            scale,
            norm: weights.rms_norm(&name("o_norm"), head_dim, norm)?,
            output: weights.linear(&name("o_proj"), hidden, all, false)?,
            device: weights.device().clone(),
            dtype: weights.dtype(),
            config,
        })
    }
}

impl Mixer for DeltaAttention {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        let DeltaConfig {
            heads, head_dim, ..
        } = self.config;
        let (length, all) = (x.shape()[0], heads * head_dim);
        let [recent, tables] = &cache.parts;

        let parts = self.input.forward(x)?;
        let by_head = |x: &Tensor, part: usize| {
            let part = x.slice(1, part * all..(part + 1) * all)?;
            part.reshape([length, heads, head_dim])
        };
        let qkv = parts.slice(1, 0..3 * all)?;
        let qkv = causal_conv1d_silu(&qkv, &self.mixing, recent, pages)?;
        let (q, k, v) = (by_head(&qkv, 0)?, by_head(&qkv, 1)?, by_head(&qkv, 2)?);

        let fade = add(&by_head(&parts, 4)?.cast(DType::F32)?, &self.bias)?;
        let fade = sigmoid(&mul(&fade, &self.scale)?)?;
        let keep = exp(&affine(&fade, self.config.fastest, 0.0)?)?;
        let learn = match &self.learning {
            Some(learning) => learning.forward(x)?,
            None => parts.slice(1, 5 * all..5 * all + heads)?,
        };
        let learn = sigmoid(&learn.cast(DType::F32)?)?;

        let y = gated_delta(&q, &k, &v, &keep, &learn, tables, pages)?;
        let y = glu(&self.norm.forward(&y)?, &by_head(&parts, 3)?)?;
        self.output.forward(&y.reshape([length, all])?)
    }

    fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let DeltaConfig {
            heads,
            head_dim,
            window,
            ..
        } = self.config;
        let recent = [room.sequences, window - 1, 3 * heads * head_dim];
        let tables = [room.sequences, heads, head_dim, head_dim];
        // Half the size, for models that round anyway
        let exact = self.dtype == DType::F32;
        let tables_dtype = if exact { DType::F32 } else { DType::F16 };
        Ok(LayerCache {
            per: Per::Sequence,
            parts: [
                Tensor::zeros(recent, self.dtype, &self.device)?,
                Tensor::zeros(tables, tables_dtype, &self.device)?,
            ],
        })
    }
}
