use nn::{
    DType, Device, Linear, Tensor, add, affine, cat, causal_conv1d_silu, exp, gated_delta, mul,
    sigmoid, silu, softplus,
};

use super::config::ProductConfig;
use crate::{
    Result,
    config::Norm,
    decoder::{AnyNorm, LayerCache, Per, Room, Step},
    weights::Weights,
};

/// The same as [`GatedDelta`](crate::layers::GatedDelta), but each token changes the table
/// several times before it is read. It fades only once.
pub(super) struct Product {
    config: ProductConfig,
    /// Values, keys, queries, gates, how fast each head learns, and how fast it forgets
    input: Linear,
    /// `[window, channels]`, for the first three
    mixing: Tensor,
    forget_bias: Tensor,
    /// Below 0
    forget_scale: Tensor,
    norm: AnyNorm,
    output: Linear,
    device: Device,
    dtype: DType,
}

impl ProductConfig {
    /// The size of each part that the first layer makes
    fn sizes(&self) -> [usize; 6] {
        let (keys, values) = (self.key_heads * self.key_dim, self.heads * self.value_dim);
        let many = self.many;
        [
            many * values,
            many * keys,
            keys,
            values,
            many * self.heads,
            self.heads,
        ]
    }

    fn channels(&self) -> usize {
        self.sizes()[..3].iter().sum()
    }
}

impl Product {
    pub fn open(weights: &Weights, name: &str, config: ProductConfig, norm: Norm) -> Result<Self> {
        let ProductConfig {
            hidden,
            heads,
            key_heads,
            value_dim,
            window,
            ..
        } = config;
        let name = |part: &str| format!("{name}.{part}");
        let parts = ["v", "k", "q", "z", "b", "a"]
            .into_iter()
            .zip(config.sizes());
        let parts: Vec<_> = parts
            .map(|(part, size)| (name(&format!("{part}_proj")), size))
            .collect();
        let values = heads * value_dim;
        let norm = Norm {
            groups: key_heads,
            ..norm
        };
        Ok(Self {
            input: weights.joined(&parts, hidden, false)?,
            mixing: weights.convolution(&[(name("conv1d"), config.channels())], window)?,
            forget_bias: weights.tensor_as(&name("dt_bias"), &[heads], DType::F32)?,
            forget_scale: weights.forget_scale(&name("A_log"), &[heads])?,
            norm: weights.norm(&name("norm"), values, norm)?,
            output: weights.linear(&name("out_proj"), hidden, values, false)?,
            device: weights.device().clone(),
            dtype: weights.dtype(),
            config,
        })
    }

    pub fn forward(&self, x: &Tensor, step: &Step, cache: &LayerCache) -> nn::Result<Tensor> {
        let ProductConfig {
            heads,
            key_heads,
            key_dim,
            value_dim,
            many,
            ..
        } = self.config;
        let length = x.shape()[0];
        let [recent, tables] = &cache.parts;
        let all = self.input.forward(x)?;
        let channels = self.config.channels();
        let first = all.slice(1, 0..channels)?;
        let first = causal_conv1d_silu(&first, &self.mixing, recent, step.pages)?;

        // Each token is `many` positions.
        let long = length * many;
        let [of_values, of_keys, ..] = self.config.sizes();
        let v = first.slice(1, 0..of_values)?;
        let k = first.slice(1, of_values..of_values + of_keys)?;
        let q = first.slice(1, of_values + of_keys..channels)?;
        let same = Tensor::zeros([1, many, 1], self.dtype, &self.device)?;
        let q = add(&q.reshape([length, 1, key_heads * key_dim])?, &same)?;

        let after = channels + heads * value_dim;
        let learn = all.slice(1, after..after + many * heads)?;
        let learn = sigmoid(&learn.reshape([long, heads])?.cast(DType::F32)?)?;
        let forget = all.slice(1, after + many * heads..all.shape()[1])?;
        let forget = softplus(&add(&forget.cast(DType::F32)?, &self.forget_bias)?)?;
        let keep = exp(&mul(&forget, &self.forget_scale)?)?.reshape([length, 1, heads])?;
        let rest = Tensor::zeros([length, many - 1, heads], DType::F32, &self.device)?;
        let keep = cat(&[&keep, &affine(&rest, 1.0, 1.0)?], 1)?;

        let y = gated_delta(
            &q.reshape([long, key_heads, key_dim])?,
            &k.reshape([long, key_heads, key_dim])?,
            &v.reshape([long, heads, value_dim])?,
            &keep.reshape([long, heads])?,
            &learn,
            tables,
            step.several(many)?,
        )?;
        // Only what the last one reads counts.
        let values = heads * value_dim;
        let y = y
            .reshape([length, many, values])?
            .slice(1, many - 1..many)?;
        let gates = all.slice(1, channels..after)?;
        let y = mul(&y.reshape([length, values])?, &silu(&gates)?)?;
        self.output.forward(&self.norm.forward(&y)?)
    }

    pub fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let ProductConfig {
            heads,
            key_dim,
            value_dim,
            window,
            ..
        } = self.config;
        let recent = [room.sequences, window - 1, self.config.channels()];
        // As in `GatedDelta`
        let exact = self.dtype == DType::F32;
        let tables_dtype = if exact { DType::F32 } else { DType::F16 };
        let tables = [room.sequences, heads, key_dim, value_dim];
        Ok(LayerCache {
            per: Per::Sequence,
            parts: [
                Tensor::zeros(recent, self.dtype, &self.device)?,
                Tensor::zeros(tables, tables_dtype, &self.device)?,
            ],
        })
    }
}
