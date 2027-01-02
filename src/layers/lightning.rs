use nn::{DType, Device, Linear, Pages, RmsNorm, Tensor, add, affine, glu, selective_scan};

use super::Rope;
use crate::{
    Result,
    config::Norm,
    decoder::{AnyNorm, LayerCache, Mixer, Per, Room},
    weights::Weights,
};

/// What differs between models in [`Lightning`].
#[derive(Clone)]
pub(crate) struct LightningConfig {
    pub hidden: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub rope: Rope,
    /// For queries and keys
    pub norm: Norm,
    /// For the results of all heads together
    pub output_norm: Norm,
    /// Multiplies how fast each head forgets
    pub fading: f32,
}

/// Lightning attention: linear attention that adds up what it has seen, where each head
/// forgets at a speed of its own that never changes.
pub(crate) struct Lightning {
    config: LightningConfig,
    /// Queries, keys, values and gates, next to each other
    input: Linear,
    norms: [RmsNorm; 2],
    /// What is left of older positions after each step, as `[1, heads]`
    keep: Tensor,
    output_norm: AnyNorm,
    output: Linear,
    device: Device,
}

impl Lightning {
    pub fn open(weights: &Weights, name: &str, mut config: LightningConfig) -> Result<Self> {
        config.rope = config.rope.to_device(weights.device())?;
        let LightningConfig {
            hidden,
            heads,
            head_dim,
            ..
        } = config;
        let all = heads * head_dim;
        let name = |part: &str| format!("{name}.{part}");
        // Some files already have queries, keys and values as one matrix.
        let mut input = if weights.has(&name("qkv_proj.weight")) {
            vec![(name("qkv_proj"), 3 * all)]
        } else {
            ["q_proj", "k_proj", "v_proj"]
                .map(|part| (name(part), all))
                .to_vec()
        };
        input.push((name("g_proj"), all));
        let norm = |part| weights.rms_norm(&name(part), head_dim, config.norm);
        let keep = slopes(heads).into_iter();
        let keep: Vec<_> = keep.map(|slope| (-slope * config.fading).exp()).collect();
        Ok(Self {
            input: weights.joined(&input, hidden, false)?,
            norms: [norm("q_norm")?, norm("k_norm")?],
            keep: Tensor::from_slice(&keep, [1, heads], weights.device())?,
            output_norm: weights.norm(&name("o_norm"), all, config.output_norm)?,
            output: weights.linear(&name("o_proj"), hidden, all, false)?,
            device: weights.device().clone(),
            config,
        })
    }
}

/// How fast each head forgets: the first one fastest, as in ALiBi.
fn slopes(heads: usize) -> Vec<f32> {
    let of_power = |heads: usize| {
        let start = (-8.0 / heads as f32).exp2();
        (1..=heads as i32).map(move |head| start.powi(head))
    };
    if heads.is_power_of_two() {
        return of_power(heads).collect();
    }
    // The others are between those of the next smaller power of two.
    let power = heads.next_power_of_two() / 2;
    let between = of_power(2 * power).step_by(2).take(heads - power);
    of_power(power).chain(between).collect()
}

impl Mixer for Lightning {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        let LightningConfig {
            heads,
            head_dim,
            ref rope,
            ..
        } = self.config;
        let (length, all) = (x.shape()[0], heads * head_dim);
        let parts = self.input.forward(x)?;
        let part = |index: usize| parts.slice(1, index * all..(index + 1) * all);
        let turned = |index: usize| {
            let x = part(index)?.reshape([1, length, heads, head_dim])?;
            let x = self.norms[index].forward(&x)?.transpose(1, 2)?;
            let x = rope.turn(&x, pages.positions())?.transpose(1, 2)?;
            x.reshape([length, heads, head_dim])
        };
        let (q, k) = (turned(0)?, turned(1)?);
        let v = part(2)?.reshape([length, heads, head_dim])?;

        let none = Tensor::zeros([length, heads], DType::F32, &self.device)?;
        let keep = add(&none, &self.keep)?;
        // The usual scale of attention
        let rate = affine(&none, 1.0, (head_dim as f32).sqrt().recip())?;
        let y = selective_scan(&q, &k, &v, &keep, &rate, &cache.parts[0], pages)?;
        let y = self.output_norm.forward(&y.reshape([length, all])?)?;
        self.output.forward(&glu(&y, &part(3)?)?)
    }

    fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let LightningConfig {
            heads, head_dim, ..
        } = self.config;
        let tables = [room.sequences, heads, head_dim, head_dim];
        Ok(LayerCache {
            per: Per::Sequence,
            parts: [
                Tensor::zeros(tables, DType::F32, &self.device)?,
                Tensor::zeros([0], DType::F32, &self.device)?,
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::slopes;

    #[test]
    fn each_head_forgets_slower_than_the_one_before() {
        assert_eq!(slopes(4), [0.25, 0.0625, 0.015625, 0.00390625]);
        assert_eq!(slopes(8)[..2], [0.5, 0.25]);
        // Four as above, then the first and the third of eight
        assert_eq!(slopes(6)[4..], [0.5, 0.125]);
    }
}
