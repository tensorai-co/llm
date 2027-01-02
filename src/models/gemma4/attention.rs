use nn::{AttentionOptions, DType, Device, Linear, RmsNorm, Tensor, attention, rms_norm};

use super::config::Attention as AttentionConfig;
use crate::{
    Result,
    config::Sizes,
    decoder::{LayerCache, Per, Room, Step},
    weights::Weights,
};

/// Attention where everything is normalized. Some layers have only queries, and use the
/// keys and values of an earlier layer.
pub(in crate::models) struct Attention {
    config: AttentionConfig,
    /// Queries, keys and values, next to each other
    input: Linear,
    output: Linear,
    query_norm: RmsNorm,
    /// Missing if the keys are from another layer
    key_norm: Option<RmsNorm>,
    /// The layer that has the keys and values
    source: usize,
    eps: f32,
    device: Device,
    dtype: DType,
}

impl Attention {
    pub fn open(
        weights: &Weights,
        name: &str,
        (mut config, sizes): (AttentionConfig, &Sizes),
        (index, source): (usize, usize),
    ) -> Result<Self> {
        config.rope = config.rope.to_device(weights.device())?;
        let (hidden, head_dim) = (sizes.hidden, config.head_dim);
        let results = config.heads * head_dim;
        let keys = config.key_heads * head_dim;
        let name = |part: &str| format!("{name}.{part}");
        let norm = |part| weights.rms_norm(&name(part), head_dim, sizes.norm);
        let mut inputs = vec![(name("q_proj"), results)];
        let is_own = source == index;
        if is_own {
            inputs.push((name("k_proj"), keys));
            if !config.values_are_keys {
                inputs.push((name("v_proj"), keys));
            }
        } else {
            // Some files have them anyway.
            for part in ["k_proj", "v_proj", "k_norm", "v_norm"] {
                weights.ignore_weight(&name(part));
            }
        }
        Ok(Self {
            input: weights.joined(&inputs, hidden, false)?,
            output: weights.linear(&name("o_proj"), hidden, results, false)?,
            query_norm: norm("q_norm")?,
            key_norm: is_own.then(|| norm("k_norm")).transpose()?,
            source,
            eps: sizes.norm.eps,
            device: weights.device().clone(),
            dtype: weights.dtype(),
            config,
        })
    }

    pub fn forward(&self, x: &Tensor, step: &Step) -> nn::Result<Tensor> {
        let AttentionConfig {
            heads,
            key_heads,
            head_dim,
            ..
        } = self.config;
        let length = x.shape()[0];
        let all = self.input.forward(x)?;
        let all = all.reshape([1, length, all.shape()[1] / head_dim, head_dim])?;
        let part = |start, count| all.slice(2, start..start + count);
        let positions = step.pages.positions();
        let turn = |x: Tensor| self.config.rope.forward(&x.transpose(1, 2)?, positions);

        let q = turn(self.query_norm.forward(&part(0, heads)?)?)?;
        let [keys, values] = &step.caches[self.source][0].parts;
        if let Some(norm) = &self.key_norm {
            let k = part(heads, key_heads)?;
            let v = if self.config.values_are_keys {
                k.clone()
            } else {
                part(heads + key_heads, key_heads)?
            };
            let slots = step.pages.slots();
            keys.index_copy(2, slots, &turn(norm.forward(&k)?)?)?;
            values.index_copy(2, slots, &rms_norm(&v, None, self.eps)?.transpose(1, 2)?)?;
        }
        let mut options = AttentionOptions::new()
            .causal(true)
            .pages(step.pages.clone());
        options.window = self.config.window;
        // Only the layers with a window read pictures in both directions, if any do.
        options.only_past = self.config.window.is_none();
        options.scale = Some(1.0);
        let y = attention(&q, keys, values, &options)?.transpose(1, 2)?;
        self.output.forward(&y.reshape([length, heads * head_dim])?)
    }

    pub fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        if self.key_norm.is_none() {
            return Ok(Vec::new());
        }
        let shape = [
            1,
            self.config.key_heads,
            room.positions,
            self.config.head_dim,
        ];
        let empty = || Tensor::zeros(shape, self.dtype, &self.device);
        Ok(vec![LayerCache {
            per: Per::Position,
            parts: [empty()?, empty()?],
        }])
    }
}
