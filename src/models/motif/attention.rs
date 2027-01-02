use nn::{AttentionOptions, DType, Device, Linear, Pages, RmsNorm, Tensor, affine, attention, sub};

use crate::{
    Result,
    config::Norm,
    decoder::{LayerCache, Mixer, Per, Room},
    layers::{Rope, by_part},
    weights::Weights,
};

#[derive(Clone)]
pub(super) struct DifferentialConfig {
    pub hidden: usize,
    /// Each group has a query for noise and two keys, and all its queries share the values.
    pub groups: usize,
    /// Other queries of each group
    pub queries: usize,
    /// The values of each group are twice as large.
    pub head_dim: usize,
    pub rope: Rope,
    /// For the results
    pub eps: f32,
}

/// Differential attention: in each group, what the last query finds counts as noise, and is
/// taken away from what the others find.
pub(super) struct Differential {
    config: DifferentialConfig,
    /// The queries of all groups, and then those for noise. The same for `k`.
    q: Linear,
    k: Linear,
    v: Linear,
    /// How much of the noise to take away
    noise: f32,
    norm: RmsNorm,
    /// Multiplies the results
    scale: f32,
    output: Linear,
    device: Device,
    dtype: DType,
}

impl Differential {
    pub fn open(
        weights: &Weights,
        name: &str,
        mut config: DifferentialConfig,
        index: usize,
    ) -> Result<Self> {
        config.rope = config.rope.to_device(weights.device())?;
        let DifferentialConfig {
            hidden,
            groups,
            queries,
            head_dim,
            ..
        } = config;
        let name = |part: &str| format!("{name}.{part}");
        let one = groups * head_dim;
        let learned = |number: usize| -> Result<f32> {
            let read = |part| {
                let part = name(&format!("lambda_{part}{number}"));
                weights.tensor_as(&part, &[head_dim], DType::F32)
            };
            let (q, k) = (read("q")?.to_vec::<f32>()?, read("k")?.to_vec::<f32>()?);
            Ok(q.iter().zip(&k).map(|(q, k)| q * k).sum::<f32>().exp())
        };
        let start = 0.8 - 0.6 * (-0.3 * (index as f32 - 1.0)).exp();
        let norm = Norm::rms(config.eps);
        let q = by_part(groups, &[queries * one, one]);
        Ok(Self {
            q: weights.reordered(&name("q_proj"), &q, hidden)?,
            k: weights.reordered(&name("k_proj"), &by_part(groups, &[one, one]), hidden)?,
            v: weights.linear(&name("v_proj"), 2 * one, hidden, false)?,
            noise: learned(1)? - learned(2)? + start,
            norm: weights.rms_norm(&name("subln"), 2 * head_dim, norm)?,
            scale: 1.0 - start,
            output: weights.linear(&name("o_proj"), hidden, 2 * queries * one, false)?,
            device: weights.device().clone(),
            dtype: weights.dtype(),
            config,
        })
    }
}

impl Mixer for Differential {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        let DifferentialConfig {
            groups,
            queries,
            head_dim,
            ref rope,
            ..
        } = self.config;
        let length = x.shape()[0];
        let [keys, values] = &cache.parts;
        let turned = |layer: &Linear| {
            let x = layer.forward(x)?;
            let heads = x.shape()[1] / head_dim;
            let x = x.reshape([1, length, heads, head_dim])?.transpose(1, 2)?;
            rope.turn(&x, pages.positions())
        };
        let q = turned(&self.q)?;
        keys.index_copy(2, pages.slots(), &turned(&self.k)?)?;
        let v = self.v.forward(x)?;
        let v = v.reshape([1, length, groups, 2 * head_dim])?;
        values.index_copy(2, pages.slots(), &v.transpose(1, 2)?)?;

        let options = AttentionOptions::new().causal(true).pages(pages.clone());
        let found = |start: usize, count: usize, key: usize| {
            let q = q.slice(1, start..start + count * groups)?;
            let keys = keys.slice(1, key * groups..(key + 1) * groups)?;
            let y = attention(&q, &keys, values, &options)?;
            y.reshape([groups, count, length, 2 * head_dim])
        };
        let y = found(0, queries, 0)?;
        let noise = affine(&found(queries * groups, 1, 1)?, self.noise, 0.0)?;
        let y = affine(&self.norm.forward(&sub(&y, &noise)?)?, self.scale, 0.0)?;
        let y = y.reshape([groups * queries, length, 2 * head_dim])?;
        let y = y.transpose(0, 1)?;
        self.output
            .forward(&y.reshape([length, 2 * queries * groups * head_dim])?)
    }

    fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let DifferentialConfig {
            groups, head_dim, ..
        } = self.config;
        let empty = |heads, size| {
            let shape = [1, heads, room.positions, size];
            Tensor::zeros(shape, self.dtype, &self.device)
        };
        Ok(LayerCache {
            per: Per::Position,
            parts: [empty(2 * groups, head_dim)?, empty(groups, 2 * head_dim)?],
        })
    }
}
