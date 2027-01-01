use nn::{Linear, Tensor, add};

use super::config::ExpertsConfig;
use crate::{
    Result,
    decoder::FeedForward,
    layers::{Between, Plain, Router, TwoLayers, share_out, squares},
    weights::Weights,
};

/// Many small [`Plain`] layers, of which each position uses a few, and one for all.
pub(in crate::models) struct Experts {
    router: Router,
    layers: TwoLayers,
    /// Before and after the experts, if they get fewer values
    narrow: Option<[Linear; 2]>,
    shared: Plain,
}

impl Experts {
    pub fn new(
        router: Router,
        layers: TwoLayers,
        narrow: Option<[Linear; 2]>,
        shared: Plain,
    ) -> Self {
        Self {
            router,
            layers,
            narrow,
            shared,
        }
    }

    pub(super) fn open(
        weights: &Weights,
        name: &str,
        hidden: usize,
        config: &ExpertsConfig,
    ) -> Result<Self> {
        let ExpertsConfig { count, inner, .. } = *config;
        let size = config.narrow.unwrap_or(hidden);
        let part = |part: &str| -> Vec<_> {
            let name = |expert| format!("{name}.experts.{expert}.{part}");
            (0..count).map(name).collect()
        };
        let name = |part: &str| format!("{name}.{part}");
        let narrow = |size| -> Result<_> {
            Ok([
                weights.linear(&name("fc1_latent_proj"), size, hidden, false)?,
                weights.linear(&name("fc2_latent_proj"), hidden, size, false)?,
            ])
        };
        let (sizes, per_token) = ([count, hidden], config.per_token);
        Ok(Self {
            router: Router::open(weights, &name("gate"), sizes, per_token, config.router)?,
            layers: TwoLayers {
                first: weights.stack(&part("up_proj"), inner, size)?,
                second: weights.stack(&part("down_proj"), size, inner)?,
                biases: None,
            },
            narrow: config.narrow.map(narrow).transpose()?,
            shared: Plain::open(
                weights,
                &name("shared_experts"),
                [hidden, config.shared],
                Between::Squares,
            )?,
        })
    }
}

impl FeedForward for Experts {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let (experts, shares) = self.router.forward(x)?;
        let run = |x: &Tensor| {
            share_out(x, &experts, &shares, |x, experts| {
                self.layers.forward(x, experts, squares)
            })
        };
        let y = match &self.narrow {
            Some([before, after]) => after.forward(&run(&before.forward(x)?)?)?,
            None => run(x)?,
        };
        add(&y, &self.shared.forward(x)?)
    }
}
