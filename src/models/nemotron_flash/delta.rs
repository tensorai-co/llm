use nn::{
    DType, Device, Linear, Pages, RmsNorm, Tensor, affine, causal_conv1d_silu, gated_delta, sigmoid,
};

use crate::{
    Result,
    decoder::{LayerCache, Mixer, Per, Room},
    weights::Weights,
};

/// How many positions the convolutions see
const WINDOW: usize = 4;

/// Linear attention that remembers a table for each head, as in [`gated_delta`], but never
/// forgets on its own. New values only replace older ones. This is DeltaNet.
pub(super) struct Delta {
    heads: usize,
    head_dim: usize,
    /// Queries, keys and values, next to each other
    input: Linear,
    /// How fast each head learns
    rate: Linear,
    /// `[window, channels]`
    mixing: Tensor,
    norm: RmsNorm,
    output: Linear,
    device: Device,
    dtype: DType,
}

impl Delta {
    pub fn open(weights: &Weights, name: &str, hidden: usize, heads: usize) -> Result<Self> {
        let parts =
            |end: &str| ["q", "k", "v"].map(|part| (format!("{name}.{part}_{end}"), hidden));
        let head_dim = hidden / heads;
        let norm = weights.tensor(&format!("{name}.o_norm.weight"), &[head_dim])?;
        Ok(Self {
            heads,
            head_dim,
            input: weights.joined(&parts("proj"), hidden, false)?,
            rate: weights.linear(&format!("{name}.b_proj"), heads, hidden, false)?,
            mixing: weights.convolution(&parts("conv1d"), WINDOW)?,
            norm: RmsNorm::new(norm, 1e-5),
            output: weights.linear(&format!("{name}.o_proj"), hidden, hidden, false)?,
            device: weights.device().clone(),
            dtype: weights.dtype(),
        })
    }

    fn values(&self) -> usize {
        self.heads * self.head_dim
    }
}

impl Mixer for Delta {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        let (length, values) = (x.shape()[0], self.values());
        let [recent, tables] = &cache.parts;
        let all = causal_conv1d_silu(&self.input.forward(x)?, &self.mixing, recent, pages)?;
        let part = |index: usize| {
            let part = all.slice(1, index * values..(index + 1) * values)?;
            part.reshape([length, self.heads, self.head_dim])
        };
        let rate = sigmoid(&self.rate.forward(x)?.cast(DType::F32)?)?;
        let keep = affine(&rate, 0.0, 1.0)?;
        let (q, k, v) = (part(0)?, part(1)?, part(2)?);
        let y = gated_delta(&q, &k, &v, &keep, &rate, tables, pages)?;
        // Without the factor that `gated_delta` has
        let y = affine(&y, (self.head_dim as f32).sqrt(), 0.0)?;
        let y = self.norm.forward(&y)?;
        self.output.forward(&y.reshape([length, values])?)
    }

    fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let recent = [room.sequences, WINDOW - 1, 3 * self.values()];
        let tables = [room.sequences, self.heads, self.head_dim, self.head_dim];
        // As in `GatedDelta`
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
