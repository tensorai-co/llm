use nn::{DType, Tensor, Weight, embedding, grouped_linear, mul, softmax, top_k, weighted_sum};

/// Sends each row of `x` to the experts with the best `scores`, and adds up what they
/// give. `factors` has one more factor for each expert, as `[experts, 1]`.
///
/// `run` gets `x` and the experts, as `I32` and `[rows, experts for each]`. It returns one
/// row for each expert of each row, as `[rows * experts for each, hidden]`.
pub(crate) fn mixture(
    x: &Tensor,
    scores: &Tensor,
    experts_per_token: usize,
    factors: Option<&Tensor>,
    run: impl Fn(&Tensor, &Tensor) -> nn::Result<Tensor>,
) -> nn::Result<Tensor> {
    let (length, count) = (x.shape()[0], experts_per_token);
    let (best, experts) = top_k(scores, count)?;
    // The shares of the chosen experts add up to 1.
    let mut shares = softmax(&best.cast(DType::F32)?)?;
    if let Some(factors) = factors {
        let factors = embedding(&experts, &factors.cast(DType::F32)?)?;
        shares = mul(&shares, &factors.reshape([length, count])?)?;
    }
    share_out(x, &experts, &shares, run)
}

/// Sends each row of `x` to its `experts`, and adds up what they give, multiplied with
/// their `shares`. Both are `[rows, experts for each]`.
pub(crate) fn share_out(
    x: &Tensor,
    experts: &Tensor,
    shares: &Tensor,
    run: impl Fn(&Tensor, &Tensor) -> nn::Result<Tensor>,
) -> nn::Result<Tensor> {
    let &[length, count] = experts.shape() else {
        unreachable!("`experts` has two dimensions");
    };
    let y = run(x, experts)?.reshape([length, count, x.shape()[1]])?;
    weighted_sum(&y, &shares.cast(DType::F32)?)
}

/// What each expert does: a layer, something between, and another layer.
pub(crate) struct TwoLayers {
    pub first: Weight,
    pub second: Weight,
    /// A row for each expert, for both layers
    pub biases: Option<[Tensor; 2]>,
}

impl TwoLayers {
    /// For the `run` of [`mixture`] and [`share_out`]
    pub fn forward(
        &self,
        x: &Tensor,
        experts: &Tensor,
        activation: impl Fn(&Tensor) -> nn::Result<Tensor>,
    ) -> nn::Result<Tensor> {
        let bias = |index: usize| self.biases.as_ref().map(|biases| &biases[index]);
        let y = grouped_linear(x, &self.first, bias(0), experts)?;
        // From here on, each expert has a row of its own.
        let (rows, inner) = (experts.len(), y.shape()[2]);
        let y = activation(&y.reshape([rows, inner])?)?;
        grouped_linear(&y, &self.second, bias(1), &experts.reshape([rows])?)
    }
}
