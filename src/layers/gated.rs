use nn::{Linear, Tensor, swiglu};

use crate::decoder::FeedForward;

/// Two layers side by side, where one decides how much of the other to keep.
pub(crate) struct Gated {
    pub gate: Linear,
    pub up: Linear,
    pub down: Linear,
}

impl FeedForward for Gated {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        self.down
            .forward(&swiglu(&self.gate.forward(x)?, &self.up.forward(x)?)?)
    }
}
