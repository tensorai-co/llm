use nn::{AttentionOptions, DType, Device, Linear, Pages, RmsNorm, Tensor, affine, attention, sub};

use crate::{
    Result,
    config::{Norm, Sizes},
    decoder::{LayerCache, Mixer, Per, Room},
    weights::Weights,
};

/// Differential attention: heads come in pairs, and what the second one finds counts as noise,
/// which is taken away from what the first one finds. Both share the values.
pub(super) struct Differential {
    /// Pairs of queries, and of keys
    pairs: usize,
    key_pairs: usize,
    head_dim: usize,
    /// Queries, keys and values, next to each other. Some layers have only queries, and read
    /// the keys and values of another one.
    input: Linear,
    has_keys: bool,
    /// How many of the last positions each one sees
    window: Option<usize>,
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
        sizes: &Sizes,
        index: usize,
        window: Option<usize>,
        has_keys: bool,
    ) -> Result<Self> {
        let (hidden, head_dim) = (sizes.hidden, sizes.head_dim);
        let name = |part: &str| format!("{name}.{part}");
        let learned = |number: usize| -> Result<f32> {
            let read = |part| {
                let part = name(&format!("inner_cross_attn.lambda_{part}{number}"));
                weights.tensor_as(&part, &[head_dim], DType::F32)
            };
            let (q, k) = (read("q")?.to_vec::<f32>()?, read("k")?.to_vec::<f32>()?);
            Ok(q.iter().zip(&k).map(|(q, k)| q * k).sum::<f32>().exp())
        };
        let start = 0.8 - 0.6 * (-0.3 * index as f32).exp();
        let results = sizes.heads * head_dim;
        let keys = if has_keys {
            2 * sizes.key_heads * head_dim
        } else {
            0
        };
        let norm = name("inner_cross_attn.subln");
        Ok(Self {
            pairs: sizes.heads / 2,
            key_pairs: sizes.key_heads / 2,
            head_dim,
            input: weights.linear(&name("Wqkv"), results + keys, hidden, true)?,
            has_keys,
            window,
            noise: learned(1)? - learned(2)? + start,
            norm: weights.rms_norm(&norm, 2 * head_dim, Norm::rms(1e-5))?,
            scale: 1.0 - start,
            output: weights.linear(&name("out_proj"), hidden, results, true)?,
            device: weights.device().clone(),
            dtype: weights.dtype(),
        })
    }
}

impl Mixer for Differential {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        let Self {
            pairs,
            key_pairs,
            head_dim,
            ..
        } = *self;
        let length = x.shape()[0];
        let [keys, values] = &cache.parts;
        let all = self.input.forward(x)?;
        let results = 2 * pairs * head_dim;
        // The first heads of all pairs, and then the second ones
        let split = |start: usize, pairs: usize| {
            let part = all.slice(1, start..start + 2 * pairs * head_dim)?;
            let part = part.reshape([length, pairs, 2, head_dim])?;
            let part = part.transpose(1, 2)?;
            part.reshape([1, length, 2 * pairs, head_dim])?
                .transpose(1, 2)
        };
        let q = split(0, pairs)?;
        if self.has_keys {
            let size = 2 * key_pairs * head_dim;
            keys.index_copy(2, pages.slots(), &split(results, key_pairs)?)?;
            let v = all.slice(1, results + size..results + 2 * size)?;
            let v = v.reshape([1, length, key_pairs, 2 * head_dim])?;
            values.index_copy(2, pages.slots(), &v.transpose(1, 2)?)?;
        }
        let mut options = AttentionOptions::new().causal(true).pages(pages.clone());
        options.window = self.window;
        let found = |which: usize| {
            let q = q.slice(1, which * pairs..(which + 1) * pairs)?;
            let keys = keys.slice(1, which * key_pairs..(which + 1) * key_pairs)?;
            attention(&q, &keys, values, &options)
        };
        let noise = affine(&found(1)?, self.noise, 0.0)?;
        let y = self.norm.forward(&sub(&found(0)?, &noise)?)?;
        let y = affine(&y, self.scale, 0.0)?.transpose(1, 2)?;
        self.output.forward(&y.reshape([length, results])?)
    }

    fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let empty = |heads, size| {
            let shape = [1, heads, room.positions, size];
            Tensor::zeros(shape, self.dtype, &self.device)
        };
        let (pairs, size) = (self.key_pairs, self.head_dim);
        Ok(LayerCache {
            per: Per::Position,
            parts: [empty(2 * pairs, size)?, empty(pairs, 2 * size)?],
        })
    }
}
