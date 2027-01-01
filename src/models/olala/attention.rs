use nn::{
    AttentionOptions, DType, Device, Linear, RmsNorm, Tensor, add, affine, attention,
    causal_conv1d, clamp, embedding, glu, matmul, mul, silu, sub,
};

use super::config::AttentionConfig;
use crate::{
    Result,
    decoder::{LayerCache, Per, Room, Step},
    weights::Weights,
};

/// Differential attention: some heads find only noise, which is taken away from what the heads
/// with the same keys find. Keys and values are sums of a few products, and then mixed with
/// those of the last position.
pub(super) struct Differential {
    config: AttentionConfig,
    /// Everything that comes from a row, next to each other: see `forward`
    input: Linear,
    query_norm: RmsNorm,
    key_norm: RmsNorm,
    /// Multiplies the queries of each head, as `[1, heads, 1]`
    factors: Tensor,
    /// The logarithm of each position, which also multiplies the queries
    logarithms: Tensor,
    /// Gives the keys and values of the last position
    last: Tensor,
    device: Device,
    dtype: DType,
}

impl Differential {
    /// `name` is that of the whole layer.
    pub fn open(weights: &Weights, name: &str, config: AttentionConfig) -> Result<Self> {
        let AttentionConfig {
            hidden,
            heads,
            noise,
            size,
            rank,
            ..
        } = config;
        let name = |part: &str| format!("{name}.{part}");
        let parts = [
            ("mixer.c_q", heads * size),
            ("mixer.W_A_k", noise * rank),
            ("mixer.W_A_v", noise * rank),
            ("mixer.W_B_k", rank * size),
            ("mixer.W_B_v", rank * size),
            ("mixer.shift_proj_k", noise),
            ("mixer.shift_proj_v", noise),
            ("mixer.lambda_proj", noise),
            ("gate_proj", (heads - noise) * size),
        ];
        let parts = parts.map(|(part, out)| (name(part), out));
        let norm = |part| weights.rms_norm(&name(part), size, config.norm);
        let device = weights.device();
        let factors = weights.tensor_as(&name("mixer.softmax_scaler"), &[heads], DType::F32)?;
        let logarithm = |position: usize| ((position + 1).min(config.window) as f32).ln();
        let logarithms: Vec<_> = (0..config.context).map(logarithm).collect();
        let wide = 2 * noise * size;
        let last = [vec![1.0_f32; wide], vec![0.0; wide]].concat();
        Ok(Self {
            input: weights.joined(&parts, hidden, false)?,
            query_norm: norm("mixer.q_norm.norm")?,
            key_norm: norm("mixer.k_norm.norm")?,
            factors: factors.reshape([1, heads, 1])?,
            logarithms: Tensor::from_slice(&logarithms, [config.context, 1], device)?,
            last: Tensor::from_slice(&last, [2, wide], device)?.cast(weights.dtype())?,
            device: device.clone(),
            dtype: weights.dtype(),
            config,
        })
    }

    pub fn forward(&self, x: &Tensor, step: &Step, caches: &[LayerCache]) -> nn::Result<Tensor> {
        let AttentionConfig {
            heads,
            noise,
            size,
            rank,
            ..
        } = self.config;
        let (length, pages) = (x.shape()[0], step.pages);
        let all = self.input.forward(x)?;
        let mut start = 0;
        let mut next = |shape: &[usize]| {
            let end = start + shape.iter().product::<usize>();
            let part = all.slice(1, start..end)?;
            start = end;
            part.reshape([&[length], shape].concat())
        };
        let q = next(&[heads, size])?;
        let (first_k, first_v) = (next(&[noise, rank])?, next(&[noise, rank])?);
        let (second_k, second_v) = (next(&[rank, size])?, next(&[rank, size])?);
        let (share_k, share_v) = (next(&[noise, 1])?, next(&[noise, 1])?);
        let noise_share = next(&[noise, 1, 1])?;
        let gates = next(&[(heads - noise) * size])?;

        let product = |first, second| affine(&matmul(first, second)?, 1.0 / rank as f32, 0.0);
        let (k, v) = (product(&first_k, &second_k)?, product(&first_v, &second_v)?);
        let wide = noise * size;
        let both = nn::cat(
            &[&k.reshape([length, wide])?, &v.reshape([length, wide])?],
            1,
        )?;
        let [recent, _] = &caches[1].parts;
        let last = causal_conv1d(&both, &self.last, recent, pages)?;
        // The first position has nothing to mix with.
        let has_last = clamp(&pages.positions().cast(DType::F32)?, 0.0, 1.0)?;
        let has_last = has_last.reshape([length, 1, 1])?.cast(self.dtype)?;
        let mixed = |new: &Tensor, share: &Tensor, at: usize| {
            let share = glu(&has_last, share)?;
            let last = last.slice(1, at * wide..(at + 1) * wide)?;
            let last = last.reshape([length, noise, size])?;
            add(new, &mul(&share, &sub(&last, new)?)?)
        };
        let k = self.key_norm.forward(&mixed(&k, &share_k, 0)?)?;
        let v = mixed(&v, &share_v, 1)?;

        let places = embedding(pages.positions(), &self.logarithms)?;
        let factors = mul(&self.factors, &places.reshape([length, 1, 1])?)?;
        let q = self.query_norm.forward(&q)?.cast(DType::F32)?;
        let q = mul(&q, &factors)?.cast(self.dtype)?;

        let by_head = |x: &Tensor, heads| x.reshape([1, length, heads, size])?.transpose(1, 2);
        let [keys, values] = &caches[0].parts;
        keys.index_copy(2, pages.slots(), &by_head(&k, noise)?)?;
        values.index_copy(2, pages.slots(), &by_head(&v, noise)?)?;
        let options = AttentionOptions::new()
            .causal(true)
            .window(self.config.window + 1)
            .scale(1.0 / size as f32)
            .limit(self.config.limit)
            .pages(pages.clone());
        let y = attention(&by_head(&q, heads)?, keys, values, &options)?;
        // The heads with the same keys are next to each other, and the last one is for noise.
        let each = heads / noise;
        let y = y.transpose(1, 2)?.reshape([length, noise, each, size])?;
        let heard = glu(&y.slice(2, each - 1..each)?, &noise_share)?;
        let y = sub(&y.slice(2, 0..each - 1)?, &heard)?;
        mul(
            &y.reshape([length, (heads - noise) * size])?,
            &silu(&affine(&gates, 1.0, 1.15)?)?,
        )
    }

    pub fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        let (noise, size) = (self.config.noise, self.config.size);
        let empty = |shape: &[usize]| Tensor::zeros(shape, self.dtype, &self.device);
        let heads = [1, noise, room.positions, size];
        Ok(vec![
            LayerCache {
                per: Per::Position,
                parts: [empty(&heads)?, empty(&heads)?],
            },
            LayerCache {
                per: Per::Sequence,
                parts: [
                    empty(&[room.sequences, 1, 2 * noise * size])?,
                    empty(&[room.sequences, 1])?,
                ],
            },
        ])
    }
}
