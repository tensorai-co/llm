use nn::{DType, Device, Linear, Pages, Tensor, causal_conv1d, mul};

use crate::{
    Result,
    decoder::{LayerCache, Mixer, Per, Room},
    weights::Weights,
};

/// Mixes each position with the last few before it. The position decides how much of
/// itself goes in, and how much of the result to keep.
pub(super) struct Convolution {
    /// How much to let in, how much to keep, and the values, next to each other
    input: Linear,
    /// `[window, hidden]`
    mixing: Tensor,
    output: Linear,
    device: Device,
    dtype: DType,
}

impl Convolution {
    pub fn open(weights: &Weights, name: &str, hidden: usize, window: usize) -> Result<Self> {
        let name = |part: &str| format!("{name}.{part}");
        Ok(Self {
            input: weights.linear(&name("in_proj"), 3 * hidden, hidden, false)?,
            mixing: weights.convolution(&[(name("conv"), hidden)], window)?,
            output: weights.linear(&name("out_proj"), hidden, hidden, false)?,
            device: weights.device().clone(),
            dtype: weights.dtype(),
        })
    }
}

impl Mixer for Convolution {
    fn forward(&self, x: &Tensor, pages: &Pages, cache: &LayerCache) -> nn::Result<Tensor> {
        let hidden = x.shape()[1];
        let all = self.input.forward(x)?;
        let part = |index| all.slice(1, index * hidden..(index + 1) * hidden);
        let y = mul(&part(0)?, &part(2)?)?;
        let y = causal_conv1d(&y, &self.mixing, &cache.parts[0], pages)?;
        self.output.forward(&mul(&part(1)?, &y)?)
    }

    fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let [window, hidden] = [self.mixing.shape()[0], self.mixing.shape()[1]];
        let empty = |shape: [usize; 3]| Tensor::zeros(shape, self.dtype, &self.device);
        Ok(LayerCache {
            per: Per::Sequence,
            // There is no second part.
            parts: [
                empty([room.sequences, window - 1, hidden])?,
                empty([room.sequences, 0, 0])?,
            ],
        })
    }
}
