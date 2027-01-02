use nn::{
    AttentionOptions, DType, Device, Linear, Pages, RmsNorm, Tensor, attention, embedding, mean,
    round_nvfp4,
};

use super::{
    config::Look,
    index::{Index, IndexConfig},
};
use crate::{
    Result,
    config::Sizes,
    decoder::{LayerCache, Per, Room, Step},
    layers::{Chooser, list},
    weights::Weights,
};

/// Attention to what an index finds. Nothing here knows where each position is. Many of these
/// layers have only queries, and use the keys and values of an earlier one.
///
/// The model was trained with these keys and values in `NVFP4`, so they are rounded to it.
pub(super) struct Indexed {
    heads: usize,
    key_heads: usize,
    head_dim: usize,
    /// Queries, and if they are its own, keys and values, next to each other
    input: Linear,
    query_norm: RmsNorm,
    /// Missing if the keys are from another layer
    key_norm: Option<RmsNorm>,
    output: Linear,
    /// The layer that has the keys and values
    source: usize,
    /// How many tokens are in a group, if this layer keeps the keys of groups
    groups: Option<usize>,
    index: Index,
    device: Device,
    dtype: DType,
}

impl Indexed {
    pub fn open(
        weights: &Weights,
        name: &str,
        sizes: &Sizes,
        (layer, look): (usize, Look),
        index: IndexConfig,
    ) -> Result<Self> {
        let Look::Indexed {
            source,
            chooses_groups,
            keeps_groups,
        } = look
        else {
            unreachable!("other layers have another kind of attention");
        };
        let Sizes {
            hidden,
            heads,
            key_heads,
            head_dim,
            norm,
            ..
        } = *sizes;
        let name = |part: &str| format!("{name}.{part}");
        let is_own = source == layer;
        let mut inputs = vec![(name("q_proj"), heads * head_dim)];
        if is_own {
            inputs.extend(["k_proj", "v_proj"].map(|part| (name(part), key_heads * head_dim)));
        }
        let norm = |part| weights.rms_norm(&name(part), head_dim, norm);
        Ok(Self {
            heads,
            key_heads,
            head_dim,
            input: weights.joined(&inputs, hidden, false)?,
            query_norm: norm("q_norm")?,
            key_norm: is_own.then(|| norm("k_norm")).transpose()?,
            output: weights.linear(&name("o_proj"), hidden, heads * head_dim, false)?,
            source,
            groups: keeps_groups.then_some(index.size),
            index: Index::new(index, chooses_groups),
            device: weights.device().clone(),
            dtype: weights.dtype(),
        })
    }

    pub fn forward(&self, x: &Tensor, step: &Step) -> nn::Result<Tensor> {
        let Self {
            heads,
            key_heads,
            head_dim,
            ..
        } = *self;
        let (length, pages) = (x.shape()[0], step.pages);
        let all = self.input.forward(x)?;
        let all = all.reshape([1, length, all.shape()[1] / head_dim, head_dim])?;
        let part = |start, count| all.slice(2, start..start + count);

        let q = self.query_norm.forward(&part(0, heads)?)?.transpose(1, 2)?;
        let caches = &step.caches[self.source];
        let [keys, values] = &caches[0].parts;
        if let Some(norm) = &self.key_norm {
            let k = norm.forward(&part(heads, key_heads)?)?;
            let v = part(heads + key_heads, key_heads)?;
            keys.index_copy(2, pages.slots(), &round_nvfp4(&k)?.transpose(1, 2)?)?;
            values.index_copy(2, pages.slots(), &round_nvfp4(&v)?.transpose(1, 2)?)?;
            if let Some(size) = self.groups {
                let first = k.slice(2, 0..1)?.reshape([length, head_dim])?;
                self.store_groups(&first, size, pages, &caches[1])?;
            }
        }
        let of_groups = caches.get(1).map(|cache| &cache.parts[1]);
        let chosen = self
            .index
            .choose(&q, pages, (keys, of_groups), &step.left)?;
        let mut options = AttentionOptions::new().causal(true).pages(pages.clone());
        options.chosen = chosen.map(|chosen| (chosen, 1));
        let y = attention(&q, keys, values, &options)?.transpose(1, 2)?;
        self.output.forward(&y.reshape([length, heads * head_dim])?)
    }

    /// Keeps the keys of the first head before they are rounded, and makes the keys of groups
    /// that are complete now from them.
    fn store_groups(
        &self,
        keys: &Tensor,
        size: usize,
        pages: &Pages,
        cache: &LayerCache,
    ) -> nn::Result<()> {
        let page_length = pages.page_length();
        if !page_length.is_multiple_of(size) {
            let message = format!("the length of pages has to be a multiple of {size}");
            return Err(nn::Error::Shape(message));
        }
        let [of_tokens, of_groups] = &cache.parts;
        of_tokens.index_copy(0, pages.slots(), keys)?;
        let mut firsts = Vec::new();
        for sequence in pages.sequences() {
            let new = sequence.cached / size..(sequence.cached + sequence.new) / size;
            firsts.extend(new.map(|group| Chooser::slot(sequence, page_length, group * size)));
        }
        if firsts.is_empty() {
            return Ok(());
        }
        let count = firsts.len();
        let slots = list(firsts.iter().map(|first| first / size), &self.device)?;
        // A page has whole groups.
        let tokens = firsts.into_iter().flat_map(|first| first..first + size);
        let keys = embedding(&list(tokens, &self.device)?, of_tokens)?;
        let keys = keys.reshape([count, size, self.head_dim])?;
        let keys = round_nvfp4(&mean(&keys.cast(DType::F32)?, 1)?)?;
        of_groups.index_copy(0, &slots, &keys.cast(self.dtype)?)
    }

    pub fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        if self.key_norm.is_none() {
            return Ok(Vec::new());
        }
        let dim = self.head_dim;
        let all = [1, self.key_heads, room.positions, dim];
        let empty = || Tensor::zeros(all, self.dtype, &self.device);
        let mut parts = vec![[empty()?, empty()?]];
        if let Some(size) = self.groups {
            let of_groups = [room.positions.div_ceil(size), dim];
            parts.push([
                Tensor::zeros([room.positions, dim], self.dtype, &self.device)?,
                Tensor::zeros(of_groups, self.dtype, &self.device)?,
            ]);
        }
        let caches = parts.into_iter().map(|parts| LayerCache {
            per: Per::Position,
            parts,
        });
        Ok(caches.collect())
    }
}
