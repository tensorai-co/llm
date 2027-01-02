use nn::{DType, Device, Linear, Pages, Tensor, linear, mul, relu, sum};

use super::config::IndexConfig;
use crate::{
    Result,
    decoder::{AnyNorm, LayerCache, Per, Room},
    layers::Chooser,
    weights::Weights,
};

/// Finds the earlier tokens that a token should look at, so that attention does not have to see
/// all of a long text. Each token has one small key.
pub(super) struct Index {
    config: IndexConfig,
    queries: Linear,
    /// A key, and how much each head of the query counts
    input: Linear,
    /// Before the queries, and for the keys
    norms: [AnyNorm; 2],
    device: Device,
    dtype: DType,
}

impl Index {
    pub fn open(weights: &Weights, name: &str, config: IndexConfig, hidden: usize) -> Result<Self> {
        let IndexConfig {
            heads, dim, norm, ..
        } = config;
        let name = |part: &str| format!("{name}.{part}");
        let input = [(name("wk"), dim), (name("weights_proj"), heads)];
        Ok(Self {
            queries: weights.linear(&name("wq_b"), heads * dim, hidden, false)?,
            input: weights.joined(&input, hidden, false)?,
            norms: [
                weights.norm(&name("q_input_norm"), hidden, norm)?,
                weights.norm(&name("k_norm"), dim, norm)?,
            ],
            device: weights.device().clone(),
            dtype: weights.dtype(),
            config,
        })
    }

    /// Which tokens each new one sees, for [`nn::AttentionOptions::chosen`]. There is nothing to
    /// choose as long as it can see all of them.
    pub fn choose(
        &self,
        x: &Tensor,
        pages: &Pages,
        cache: &LayerCache,
    ) -> nn::Result<Option<(Tensor, usize)>> {
        let IndexConfig {
            heads, dim, most, ..
        } = self.config;
        let length = x.shape()[0];
        let [keys, _] = &cache.parts;
        let all = self.input.forward(x)?;
        let new = self.norms[1].forward(&all.slice(1, 0..dim)?)?;
        keys.index_copy(0, pages.slots(), &new)?;

        let chooser = Chooser { size: 1, most };
        if !chooser.is_needed(pages) {
            return Ok(None);
        }
        let queries = self.queries.forward(&self.norms[0].forward(x)?)?;
        let queries = queries.reshape([length, heads, dim])?.transpose(0, 1)?;
        let queries = queries.cast(DType::F32)?;
        let shares = all.slice(1, dim..dim + heads)?.cast(DType::F32)?;
        let shares = shares.transpose(0, 1)?;
        // The reference also multiplies with a fixed number, which does not change the order.
        chooser.choose(pages, keys, |rows, keys| {
            let (count, tokens) = (rows.len(), keys.shape()[0]);
            let queries = queries.slice(1, rows.clone())?;
            let queries = queries.reshape([heads * count, dim])?;
            let scores = relu(&linear(&queries, keys, None)?)?;
            let scores = scores.reshape([heads, count, tokens])?;
            let shares = shares.slice(1, rows)?.reshape([heads, count, 1])?;
            sum(&mul(&scores, &shares)?, 0)
        })
    }

    /// The keys of all tokens.
    pub fn cache(&self, room: Room) -> nn::Result<LayerCache> {
        let new = |rows| Tensor::zeros([rows, self.config.dim], self.dtype, &self.device);
        Ok(LayerCache {
            per: Per::Position,
            parts: [new(room.positions)?, new(0)?],
        })
    }
}
