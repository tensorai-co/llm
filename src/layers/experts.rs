use nn::{DType, Linear, Tensor, add, add_gated, div, sigmoid, softmax, sum, top_k};

use super::{Activation, Gated, Pair, Router, RouterConfig, TwoLayers, mixture, share_out};
use crate::{
    Error, Result,
    config::{Settings, Sizes},
    decoder::FeedForward,
    weights::Weights,
};

/// How much each of the chosen experts counts.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Shares {
    /// The `softmax` of their scores
    Chosen,
    /// The `softmax` of all scores, so that the shares add up to less than 1
    All,
    /// The `sigmoid` of each score, and whether they are then changed to add up to 1
    Each { is_normalized: bool },
    /// See [`Router`]
    Router(RouterConfig),
    /// See [`Pair`]. This is its limit.
    Pair(f32),
}

/// What differs between models in [`Experts`].
#[derive(Clone)]
pub(crate) struct ExpertsConfig {
    pub hidden: usize,
    /// How many there are
    pub count: usize,
    pub per_token: usize,
    /// Values between the two layers of an expert
    pub inner: usize,
    /// The same for the expert that every position uses, if there is one
    pub shared: Option<usize>,
    pub shares: Shares,
}

impl ExpertsConfig {
    pub fn read(settings: &mut Settings, sizes: &Sizes) -> Result<Self> {
        // Transformers has changed the name.
        let count = match settings.optional("num_local_experts")? {
            Some(count) => count,
            None => settings.size("num_experts")?,
        };
        let shared = settings.optional("shared_expert_intermediate_size")?;
        // Whether the shares of the chosen experts add up to 1
        let is_normalized = settings.optional("norm_topk_prob")?.unwrap_or(true);
        Ok(Self {
            hidden: sizes.hidden,
            count,
            per_token: settings.size("num_experts_per_tok")?,
            inner: settings.size("moe_intermediate_size")?,
            shared: shared.filter(|&size| size > 0),
            shares: if is_normalized {
                Shares::Chosen
            } else {
                Shares::All
            },
        })
    }
}

/// The same as [`Shares`], with the layer that gives the scores and the number of
/// experts for each position
enum Choice {
    Chosen(Linear, usize),
    All(Linear, usize),
    Each(Linear, usize, bool),
    Router(Box<Router>),
    Pair(Linear, Pair),
}

/// Many small [`Gated`] layers, of which each position uses a few.
pub(crate) struct Experts {
    choice: Choice,
    /// The first one gives the gates, and below them the values they apply to.
    layers: TwoLayers,
    /// The expert for every position, and how much of it to keep if not all
    shared: Option<(Gated, Option<Linear>)>,
    activation: Activation,
}

impl Experts {
    /// For models where only some of the layers have experts. The others are [`Gated`], with
    /// `inner` values between their two layers.
    pub fn open_some(
        weights: &Weights,
        name: &str,
        has_experts: bool,
        inner: usize,
        config: &ExpertsConfig,
    ) -> Result<Box<dyn FeedForward>> {
        Ok(if has_experts {
            Box::new(Self::open(weights, name, config)?)
        } else {
            Box::new(Gated::open(weights, name, config.hidden, inner)?)
        })
    }

    pub fn open(weights: &Weights, name: &str, config: &ExpertsConfig) -> Result<Self> {
        let ExpertsConfig {
            hidden,
            count,
            inner,
            ..
        } = *config;
        let joined = format!("{name}.experts.gate_up_proj");
        let layers = if weights.has(&joined) {
            let down = format!("{name}.experts.down_proj");
            TwoLayers {
                first: weights.whole_stack(&joined, [count, 2 * inner, hidden])?,
                second: weights.whole_stack(&down, [count, hidden, inner])?,
                biases: None,
            }
        } else {
            separate(weights, name, config)?
        };
        Self::with(weights, name, config, layers)
    }

    /// The same for files that have the layers of all experts in another form
    pub fn with(
        weights: &Weights,
        name: &str,
        config: &ExpertsConfig,
        layers: TwoLayers,
    ) -> Result<Self> {
        let ExpertsConfig { hidden, count, .. } = *config;
        let shared = |inner| -> Result<_> {
            let plain = format!("{name}.shared_experts");
            if weights.has(&format!("{plain}.up_proj.weight")) {
                return Ok((Gated::open(weights, &plain, hidden, inner)?, None));
            }
            let gate = format!("{name}.shared_expert_gate");
            Ok((
                Gated::open(weights, &format!("{name}.shared_expert"), hidden, inner)?,
                Some(weights.linear(&gate, 1, hidden, false)?),
            ))
        };
        let (gate, per_token) = (format!("{name}.gate"), config.per_token);
        let scores = || weights.linear(&gate, count, hidden, false);
        let choice = match config.shares {
            Shares::Chosen => Choice::Chosen(scores()?, per_token),
            Shares::All => Choice::All(scores()?, per_token),
            Shares::Each { is_normalized } => Choice::Each(scores()?, per_token, is_normalized),
            Shares::Router(router) => {
                let sizes = [count, hidden];
                let router = Router::open(weights, &gate, sizes, per_token, router)?;
                Choice::Router(Box::new(router))
            }
            Shares::Pair(limit) => {
                if per_token != 2 {
                    let message = "`num_experts_per_tok` has to be 2 for this model";
                    return Err(Error::Config(message.into()));
                }
                Choice::Pair(scores()?, Pair::new(count, limit, weights.device())?)
            }
        };
        Ok(Self {
            choice,
            layers,
            shared: config.shared.map(shared).transpose()?,
            activation: Activation::Silu,
        })
    }

    /// The same with another one between the two layers of each expert
    pub fn activation(mut self, activation: Activation) -> Self {
        self.activation = activation;
        let of_shared = |(shared, gate): (Gated, _)| (shared.activation(activation), gate);
        self.shared = self.shared.map(of_shared);
        self
    }

    /// For files that already have all experts in two pieces, under other names.
    pub fn open_joined(
        weights: &Weights,
        name: &str,
        config: &ExpertsConfig,
        shared: Option<Gated>,
    ) -> Result<Self> {
        let ExpertsConfig {
            hidden,
            count,
            inner,
            ..
        } = *config;
        let part = |part: &str| format!("{name}.{part}");
        let [router, gate_up, down] = if weights.has(&part("router.layer.weight")) {
            ["router.layer", "input_linear", "output_linear"]
        } else {
            ["router", "experts.gate_up_proj", "experts.down_proj"]
        };
        let layers = if weights.is_gguf() {
            separate(weights, name, config)?
        } else {
            TwoLayers {
                first: weights.whole_stack(&part(gate_up), [count, 2 * inner, hidden])?,
                second: weights.whole_stack(&part(down), [count, hidden, inner])?,
                biases: None,
            }
        };
        let router = weights.linear(&part(router), count, hidden, false)?;
        Ok(Self {
            choice: Choice::Chosen(router, config.per_token),
            layers,
            shared: shared.map(|shared| (shared, None)),
            activation: Activation::Silu,
        })
    }
}

/// The layers of all experts, from files with three matrices for each one
pub(crate) fn separate(weights: &Weights, name: &str, config: &ExpertsConfig) -> Result<TwoLayers> {
    let part = |expert, part| format!("{name}.experts.{expert}.{part}");
    let both = |expert| [part(expert, "gate_proj"), part(expert, "up_proj")];
    let experts = 0..config.count;
    let gate_up: Vec<_> = experts
        .clone()
        .flat_map(both)
        .map(|name| (name, config.inner))
        .collect();
    let down: Vec<_> = experts.map(|expert| part(expert, "down_proj")).collect();
    Ok(TwoLayers {
        first: weights.stack_joined(&gate_up, config.count, config.hidden)?,
        second: weights.stack(&down, config.hidden, config.inner)?,
        biases: None,
    })
}

impl FeedForward for Experts {
    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let run = |x: &Tensor, experts: &Tensor| {
            let activation = |both: &Tensor| self.activation.forward(both);
            self.layers.forward(x, experts, activation)
        };
        let y = match &self.choice {
            Choice::Chosen(scores, count) => mixture(x, &scores.forward(x)?, *count, None, run)?,
            Choice::All(scores, count) => {
                let all = softmax(&scores.forward(x)?.cast(DType::F32)?)?;
                let (shares, experts) = top_k(&all, *count)?;
                share_out(x, &experts, &shares, run)?
            }
            Choice::Each(scores, count, is_normalized) => {
                let scores = scores.forward(x)?.cast(DType::F32)?;
                let (best, experts) = top_k(&scores, *count)?;
                let mut shares = sigmoid(&best)?;
                if *is_normalized {
                    shares = div(&shares, &sum(&shares, 1)?.reshape([x.shape()[0], 1])?)?;
                }
                share_out(x, &experts, &shares, run)?
            }
            Choice::Router(router) => {
                let (experts, shares) = router.forward(x)?;
                share_out(x, &experts, &shares, run)?
            }
            Choice::Pair(scores, pair) => {
                let scores = scores.forward(x)?.cast(DType::F32)?;
                let (experts, shares) = pair.forward(&scores)?;
                share_out(x, &experts, &shares, run)?
            }
        };
        let Some((shared, gate)) = &self.shared else {
            return Ok(y);
        };
        let all = shared.forward(x)?;
        match gate {
            Some(gate) => add_gated(&y, &all, &gate.forward(x)?),
            None => add(&y, &all),
        }
    }
}
