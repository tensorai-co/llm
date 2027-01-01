use nn::{Linear, RmsNorm, Tensor, add};

use crate::{
    Error, Result,
    config::Sizes,
    decoder::FeedForward,
    layers::{Activation, ExpertsConfig, Gated, Router, Shares, TwoLayers, separate, share_out},
    weights::Weights,
};

/// Experts that get and give fewer values than the other layers, with a norm on both sides.
/// The expert for every position gets all values.
pub(super) struct NarrowExperts {
    router: Router,
    input: Linear,
    input_norm: RmsNorm,
    layers: TwoLayers,
    output_norm: RmsNorm,
    output: Linear,
    shared: Option<Gated>,
}

impl NarrowExperts {
    /// The experts get `narrow` values.
    pub fn open(
        weights: &Weights,
        name: &str,
        config: &ExpertsConfig,
        narrow: usize,
        sizes: &Sizes,
    ) -> Result<Self> {
        let Shares::Router(router) = config.shares else {
            return Err(Error::Config("these experts need a router".into()));
        };
        let (hidden, count) = (config.hidden, config.count);
        let small = ExpertsConfig {
            hidden: narrow,
            ..config.clone()
        };
        let layers = separate(weights, name, &small)?;
        let name = |part: &str| format!("{name}.{part}");
        let norm = |part| weights.rms_norm(&name(part), narrow, sizes.norm);
        let shared = |inner| Gated::open(weights, &name("shared_experts"), hidden, inner);
        let (gate, per_token) = (name("gate"), config.per_token);
        Ok(Self {
            router: Router::open(weights, &gate, [count, hidden], per_token, router)?,
            input: weights.linear(&name("fc1_latent_proj"), narrow, hidden, false)?,
            input_norm: norm("fc1_latent_norm")?,
            layers,
            output_norm: norm("fc2_latent_norm")?,
            output: weights.linear(&name("fc2_latent_proj"), hidden, narrow, false)?,
            shared: config.shared.map(shared).transpose()?,
        })
    }
}

impl FeedForward for NarrowExperts {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let (experts, shares) = self.router.forward(x)?;
        let small = self.input_norm.forward(&self.input.forward(x)?)?;
        let y = share_out(&small, &experts, &shares, |x, experts| {
            let activation = |both: &Tensor| Activation::Silu.forward(both);
            self.layers.forward(x, experts, activation)
        })?;
        let y = self.output.forward(&self.output_norm.forward(&y)?)?;
        match &self.shared {
            Some(shared) => add(&y, &shared.forward(x)?),
            None => Ok(y),
        }
    }
}
