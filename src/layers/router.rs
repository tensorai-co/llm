use nn::{
    DType, Linear, Tensor, add, affine, div, embedding, gather, sigmoid, softmax, sum, top_k,
};

use crate::{Error, Result, weights::Weights};

/// What differs between models in [`Router`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct RouterConfig {
    /// Whether the scores are the `softmax` of all, and not the `sigmoid` of each
    pub together: bool,
    /// What the shares of the chosen experts add up to. Without it, they stay as they are.
    pub total: Option<Total>,
    /// Whether the preference is for the scores before the `sigmoid`, and not after it
    pub prefers_early: bool,
    /// If the experts are in groups: how many there are, and how many each position can
    /// use
    pub groups: Option<[usize; 2]>,
}

/// What some shares add up to
#[derive(Debug, Clone, Copy)]
pub(crate) struct Total {
    pub sum: f32,
    /// Keeps the shares finite if all scores are 0
    pub eps: f32,
}

/// Chooses experts with a score and a preference for each one, as DeepSeek introduced it.
pub(crate) struct Router {
    scores: Linear,
    /// Added when the experts are chosen, but not to their shares
    preference: Tensor,
    /// The numbers of the experts in each group, as `F32`
    groups: Option<Tensor>,
    per_token: usize,
    config: RouterConfig,
}

impl Router {
    pub fn open(
        weights: &Weights,
        name: &str,
        [count, hidden]: [usize; 2],
        per_token: usize,
        config: RouterConfig,
    ) -> Result<Self> {
        // Close scores need all digits.
        let exact =
            |part, shape: &[usize]| weights.tensor_as(&format!("{name}.{part}"), shape, DType::F32);
        let groups = |[groups, chosen]: [usize; 2]| {
            let size = count / groups.max(1);
            // The best two experts decide how good a group is.
            if groups * size != count || size < 2 || chosen > groups || chosen * size < per_token {
                let message = format!("{count} experts do not fit into {groups} groups");
                return Err(Error::Config(message));
            }
            let numbers: Vec<_> = (0..count).map(|expert| expert as f32).collect();
            Ok(Tensor::from_slice(
                &numbers,
                [groups, size],
                weights.device(),
            )?)
        };
        Ok(Self {
            groups: config.groups.map(groups).transpose()?,
            scores: Linear::new(exact("weight", &[count, hidden])?, None),
            preference: weights.row(&format!("{name}.e_score_correction_bias"), count)?,
            per_token,
            config,
        })
    }

    /// The experts for each row of `x`, and their shares, for
    /// [`share_out`](super::share_out).
    pub fn forward(&self, x: &Tensor) -> nn::Result<(Tensor, Tensor)> {
        let plain = self.scores.forward(&x.cast(DType::F32)?)?;
        let scores = if self.config.together {
            softmax(&plain)?
        } else {
            sigmoid(&plain)?
        };
        let early = self.config.prefers_early;
        let ranked = add(if early { &plain } else { &scores }, &self.preference)?;
        let experts = match &self.groups {
            Some(groups) => self.within_groups(&ranked, groups)?,
            None => top_k(&ranked, self.per_token)?.1,
        };
        let shares = gather(&scores, &experts)?;
        let Some(total) = self.config.total else {
            return Ok((experts, shares));
        };
        let all = sum(&shares, 1)?.reshape([x.shape()[0], 1])?;
        let shares = div(&shares, &affine(&all, 1.0, total.eps)?)?;
        Ok((experts, affine(&shares, total.sum, 0.0)?))
    }

    /// The best experts of the best groups.
    fn within_groups(&self, ranked: &Tensor, groups: &Tensor) -> nn::Result<Tensor> {
        let (rows, [count, size]) = (ranked.shape()[0], [groups.shape()[0], groups.shape()[1]]);
        let (best, _) = top_k(&ranked.reshape([rows, count, size])?, 2)?;
        let chosen = self.config.groups.map_or(count, |[_, chosen]| chosen);
        let (_, chosen) = top_k(&sum(&best, 2)?, chosen)?;
        let members = embedding(&chosen, groups)?;
        let members = members.reshape([rows, chosen.shape()[1] * size])?;
        let ranked = gather(ranked, &members.cast(DType::I32)?)?;
        let (_, places) = top_k(&ranked, self.per_token)?;
        gather(&members, &places)?.cast(DType::I32)
    }
}
