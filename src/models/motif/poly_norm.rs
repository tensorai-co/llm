use nn::{DType, Linear, Tensor, add, affine, mul, rms_norm};

use crate::{Result, decoder::FeedForward, weights::Weights};

/// Two layers side by side, where a curve with learned numbers decides how much of the
/// second one to keep: the sum of the gate and its second and third power, each with the
/// length of one.
pub(super) struct PolyGated {
    gate_up: Linear,
    down: Linear,
    /// For the third power, the second one, and the gate itself
    factors: [f32; 3],
    bias: f32,
}

impl PolyGated {
    pub fn open(weights: &Weights, name: &str, hidden: usize, inner: usize) -> Result<Self> {
        let name = |part: &str| format!("{name}.{part}");
        let factors = weights.tensor_as(&name("act_fn.weight"), &[3], DType::F32)?;
        let factors = factors.to_vec::<f32>()?;
        let both = ["gate_proj", "up_proj"].map(|part| (name(part), inner));
        Ok(Self {
            gate_up: weights.joined(&both, hidden, false)?,
            down: weights.linear(&name("down_proj"), hidden, inner, false)?,
            factors: [factors[0], factors[1], factors[2]],
            bias: weights.number(&name("act_fn.bias"))?,
        })
    }
}

impl FeedForward for PolyGated {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let both = self.gate_up.forward(x)?;
        let inner = both.shape()[1] / 2;
        let gate = both.slice(1, 0..inner)?;
        let up = both.slice(1, inner..2 * inner)?;
        // A third power needs more digits.
        let gate = gate.cast(DType::F32)?;
        let square = mul(&gate, &gate)?;
        let cube = mul(&square, &gate)?;
        let part = |x: &Tensor, factor, bias| affine(&rms_norm(x, None, 1e-6)?, factor, bias);
        let [third, second, first] = self.factors;
        let sum = add(&part(&cube, third, 0.0)?, &part(&square, second, 0.0)?)?;
        let sum = add(&sum, &part(&gate, first, self.bias)?)?;
        self.down.forward(&mul(&sum.cast(up.dtype())?, &up)?)
    }
}
