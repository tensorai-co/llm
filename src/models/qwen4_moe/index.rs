use nn::{DType, Device, Linear, Pages, RmsNorm, Tensor, embedding, linear, mean, relu, sum};

use super::config::IndexConfig;
use crate::{
    Result,
    config::Norm,
    decoder::{LayerCache, Per, Room},
    layers::{Chooser, Rope, list},
    weights::Weights,
};

/// Finds the groups of earlier tokens that a token should look at, so that attention does not
/// have to see all of a long text. Each group has one small key.
pub(super) struct Index {
    config: IndexConfig,
    /// Queries, and one key
    input: Linear,
    /// For queries, and for the keys of groups
    norms: [RmsNorm; 2],
    rope: Rope,
    device: Device,
    dtype: DType,
}

impl Index {
    pub fn open(
        weights: &Weights,
        name: &str,
        config: IndexConfig,
        (hidden, norm): (usize, Norm),
        rope: &Rope,
    ) -> Result<Self> {
        let name = |part: &str| format!("{name}.{part}");
        let out = (config.heads + 1) * config.dim;
        let norm = |part| weights.rms_norm(&name(part), config.dim, norm);
        Ok(Self {
            input: weights.linear(&name("index_qk_proj"), out, hidden, false)?,
            norms: [norm("q_layernorm")?, norm("k_layernorm")?],
            rope: rope.to_device(weights.device())?,
            device: weights.device().clone(),
            dtype: weights.dtype(),
            config,
        })
    }

    /// Which groups each new token sees, for [`nn::AttentionOptions::chosen`], and the size of a
    /// group. There is nothing to choose as long as all of them fit.
    pub fn choose(
        &self,
        x: &Tensor,
        pages: &Pages,
        caches: &[LayerCache],
    ) -> nn::Result<Option<(Tensor, usize)>> {
        let IndexConfig {
            heads,
            dim,
            size,
            most,
        } = self.config;
        let length = x.shape()[0];
        if !pages.page_length().is_multiple_of(size) {
            let message = format!("the length of pages has to be a multiple of {size}");
            return Err(nn::Error::Shape(message));
        }
        let all = self.input.forward(x)?;
        self.store(
            &all.slice(1, heads * dim..(heads + 1) * dim)?,
            pages,
            caches,
        )?;

        let chooser = Chooser { size, most };
        if !chooser.is_needed(pages) {
            return Ok(None);
        }
        let queries = all.slice(1, 0..heads * dim)?;
        let queries = queries.reshape([1, length, heads, dim])?;
        let queries = self.norms[0].forward(&queries)?.transpose(1, 2)?;
        let queries = self.rope.forward(&queries, pages.positions())?;
        let queries = queries.reshape([heads, length, dim])?.cast(DType::F32)?;
        let [_, of_groups] = &caches[0].parts;
        chooser.choose(pages, of_groups, |rows, keys| {
            let (count, groups) = (rows.len(), keys.shape()[0]);
            let queries = queries.slice(1, rows)?.reshape([heads * count, dim])?;
            let scores = relu(&linear(&queries, keys, None)?)?;
            sum(&scores.reshape([heads, count, groups])?, 0)
        })
    }

    /// Keeps the keys of new tokens, and makes those of groups that are complete now.
    fn store(&self, keys: &Tensor, pages: &Pages, caches: &[LayerCache]) -> nn::Result<()> {
        let IndexConfig { dim, size, .. } = self.config;
        let length = keys.shape()[0];
        let [[of_tokens, of_groups], [places, _]] = [&caches[0].parts, &caches[1].parts];
        let positions = pages.positions();
        // Parts of pictures have a place in three directions, and for text all are the same.
        let of_new = match positions.shape() {
            [_] => positions.reshape([1, length])?,
            _ => positions.clone(),
        };
        let directions = Tensor::zeros([3, 1], DType::F32, &self.device)?;
        let of_new = nn::add(&of_new.cast(DType::F32)?, &directions)?;
        of_tokens.index_copy(0, pages.slots(), keys)?;
        places.index_copy(0, pages.slots(), &of_new.transpose(0, 1)?)?;

        let page_length = pages.page_length();
        let (mut tokens, mut firsts) = (Vec::new(), Vec::new());
        for sequence in pages.sequences() {
            let new = sequence.cached / size..(sequence.cached + sequence.new) / size;
            for group in new {
                let first = Chooser::slot(sequence, page_length, group * size);
                // A page has whole groups.
                tokens.extend(first..first + size);
                firsts.push(first);
            }
        }
        if firsts.is_empty() {
            return Ok(());
        }
        let count = firsts.len();
        let slots = list(firsts.iter().map(|first| first / size), &self.device)?;
        let firsts = list(firsts.into_iter(), &self.device)?;
        let keys = embedding(&list(tokens.into_iter(), &self.device)?, of_tokens)?;
        let keys = keys.reshape([count, size, dim])?.cast(DType::F32)?;
        let keys = self.norms[1].forward(&mean(&keys, 1)?.cast(self.dtype)?)?;
        let positions = embedding(&firsts, places)?.transpose(0, 1)?;
        let positions = positions.cast(DType::I32)?;
        let positions = match self.rope.is_spatial() {
            true => positions,
            false => positions.slice(0, 0..1)?.reshape([count])?,
        };
        let keys = self
            .rope
            .forward(&keys.reshape([1, 1, count, dim])?, &positions)?;
        of_groups.index_copy(0, &slots, &keys.reshape([count, dim])?)
    }

    /// The keys of tokens and of groups, and the places of the tokens.
    pub fn cache(&self, room: Room) -> nn::Result<[LayerCache; 2]> {
        let IndexConfig { dim, size, .. } = self.config;
        let new = |rows, columns, dtype| Tensor::zeros([rows, columns], dtype, &self.device);
        let parts = [
            [
                new(room.positions, dim, self.dtype)?,
                new(room.positions.div_ceil(size), dim, self.dtype)?,
            ],
            [new(room.positions, 3, DType::F32)?, new(0, 3, DType::F32)?],
        ];
        Ok(parts.map(|parts| LayerCache {
            per: Per::Position,
            parts,
        }))
    }
}
