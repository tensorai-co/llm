use nn::{DType, Linear, RmsNorm, Tensor, affine};

use super::config::ExpertsConfig;
use crate::{
    Result,
    config::Sizes,
    layers::{Activation, TwoLayers, mixture},
    weights::Weights,
};

/// Many small gated layers, of which each position uses a few. They work next to a
/// larger one that every position uses.
pub(super) struct Experts {
    router_norm: RmsNorm,
    router: Linear,
    per_token: usize,
    /// One more factor for each expert
    factors: Tensor,
    before: RmsNorm,
    layers: TwoLayers,
    after: RmsNorm,
}

impl Experts {
    /// `name` is the layer.
    pub fn open(
        weights: &Weights,
        name: &str,
        config: &ExpertsConfig,
        sizes: &Sizes,
    ) -> Result<Self> {
        let ExpertsConfig { count, inner, .. } = *config;
        let hidden = sizes.hidden;
        let name = |part: &str| format!("{name}.{part}");
        let norm = |part| weights.rms_norm(&name(part), hidden, sizes.norm);
        let router = weights.tensor_as(&name("router.scale"), &[hidden], DType::F32)?;
        let router = affine(&router, 1.0 / (hidden as f32).sqrt(), 0.0)?;
        let factors = weights.tensor_as(&name("router.per_expert_scale"), &[count], DType::F32)?;
        let stack = |part: &str, out, r#in| {
            if weights.is_gguf() {
                let each = (0..count).map(|index| name(&format!("experts.{index}.{part}")));
                return weights.stack(&each.collect::<Vec<_>>(), out, r#in);
            }
            weights.whole_stack(&name(&format!("experts.{part}")), [count, out, r#in])
        };
        Ok(Self {
            router_norm: RmsNorm::new(router, sizes.norm.eps),
            router: weights.linear(&name("router.proj"), count, hidden, false)?,
            per_token: config.per_token,
            factors: factors.reshape([count, 1])?,
            before: norm("pre_feedforward_layernorm_2")?,
            layers: TwoLayers {
                first: stack("gate_up_proj", 2 * inner, hidden)?,
                second: stack("down_proj", hidden, inner)?,
                biases: None,
            },
            after: norm("post_feedforward_layernorm_2")?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let scores = self.router.forward(&self.router_norm.forward(x)?)?;
        let (x, factors) = (self.before.forward(x)?, Some(&self.factors));
        let y = mixture(&x, &scores, self.per_token, factors, |x, experts| {
            let activation = |both: &Tensor| Activation::GeluTanh.forward(both);
            self.layers.forward(x, experts, activation)
        })?;
        self.after.forward(&y)
    }
}
