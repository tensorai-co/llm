use nn::{DType, Linear, Tensor, add, glu, mean, mul, sigmoid, silu};

use super::config::StreamsConfig;
use crate::{
    Result,
    config::Norm,
    decoder::{AnyNorm, times},
    weights::Weights,
};

/// Several streams go from layer to layer, next to each other in one row. Each part of a layer
/// has one of these: it decides for each token how much the part gets of each value, and how
/// much of the result each stream takes.
pub(super) struct Streams {
    config: StreamsConfig,
    hidden: usize,
    norm: AnyNorm,
    /// Two small layers for what the part gets
    mix: [Linear; 2],
    /// For what each stream takes. After the last layer, there is nothing to take.
    take: Option<Linear>,
}

impl Streams {
    pub fn open(
        weights: &Weights,
        name: &str,
        config: StreamsConfig,
        (hidden, norm): (usize, Norm),
        is_last: bool,
    ) -> Result<Self> {
        let StreamsConfig { count, inner } = config;
        let all = count * hidden;
        let linear = |part: &str, out, r#in| {
            let name = format!("{name}.{part}");
            weights.linear(&name, out, r#in, false)
        };
        let norm = Norm {
            groups: count,
            ..norm
        };
        let take = || linear("block_inject_weight", count, all);
        Ok(Self {
            config,
            hidden,
            norm: weights.norm(&format!("{name}.hc_norm"), all, norm)?,
            mix: [
                linear("input_mix_weight_down", inner, all)?,
                linear("input_mix_weight_up", all, inner)?,
            ],
            take: (!is_last).then(take).transpose()?,
        })
    }

    /// What a part gets, from all streams after their norm.
    fn mixed(&self, x: &Tensor) -> nn::Result<Tensor> {
        let count = self.config.count;
        let [down, up] = &self.mix;
        let gates = up.forward(&silu(&times(down.forward(x)?, 1.0 / count as f32)?)?)?;
        let x = glu(x, &gates)?.reshape([x.shape()[0], count, self.hidden])?;
        mean(&x.cast(DType::F32)?, 1)?.cast(x.dtype())
    }

    /// One row for each token, from all streams.
    pub fn together(&self, all: &Tensor) -> nn::Result<Tensor> {
        self.mixed(&self.norm.forward(all)?)
    }

    /// Runs one part of a layer. `all` is `[tokens, streams * hidden]`, and so is the result.
    pub fn run(
        &self,
        all: &Tensor,
        part: impl FnOnce(&Tensor) -> nn::Result<Tensor>,
    ) -> nn::Result<Tensor> {
        let (rows, count) = (all.shape()[0], self.config.count);
        let x = self.norm.forward(all)?;
        let y = part(&self.mixed(&x)?)?.reshape([rows, 1, self.hidden])?;
        let Some(take) = &self.take else {
            unreachable!("only the end has no layer for this, and it has no parts");
        };
        let take = sigmoid(&times(take.forward(&x)?, 1.0 / count as f32)?)?;
        let take = times(take, 2.0)?.reshape([rows, count, 1])?;
        add(all, &mul(&take, &y)?.reshape(all.shape())?)
    }
}
