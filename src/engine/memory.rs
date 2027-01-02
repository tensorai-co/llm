//! How much memory a model leaves for the cache.

use nn::{Pages, Tensor, embedding};

use super::{EngineOptions, PAGE};
use crate::{Cache, Decoder, Result, decoder::Per};

/// The size of the cache on devices that use main memory
const CPU_CACHE: usize = 8192;
/// How many states there are on those
const CPU_STATES: usize = 16;
/// If memory is short, there are as many requests at once as fit with this many tokens
/// each. Some will need more, and others less.
const REQUEST_TOKENS: usize = 1024;
/// Room for a picture is measured with one that has this many tokens, because the largest ones
/// take seconds. The memory grows with the size.
const PICTURE_TOKENS: usize = 1024;

impl EngineOptions {
    /// How many pages and how many requests fit into the memory.
    pub(super) fn room(&self, decoder: &Decoder) -> Result<(usize, usize)> {
        let pages = self.cache_tokens.map(|count| count.div_ceil(PAGE));
        let small = decoder.cache(PAGE, 1)?;
        let has_states = small.sequences().is_some();
        if let (Some(pages), false) = (pages, has_states) {
            return Ok((pages, self.requests));
        }
        let Some(left) = self.memory_left(decoder, &small)? else {
            let most = if has_states {
                CPU_STATES
            } else {
                self.requests
            };
            let pages = pages.unwrap_or(CPU_CACHE / PAGE);
            return Ok((pages, self.requests.min(most)));
        };
        if !has_states {
            return Ok((small.fits(Per::Position, left) / PAGE, self.requests));
        }
        if let Some(pages) = pages {
            let left = left.saturating_sub(small.needs(Per::Position, pages * PAGE));
            let sequences = small.fits(Per::Sequence, left).min(self.requests);
            return Ok((pages, sequences));
        }
        let needs = |count| {
            small.needs(Per::Sequence, count) + small.needs(Per::Position, count * REQUEST_TOKENS)
        };
        let sequences = (1..=self.requests)
            .rev()
            .find(|&count| needs(count) <= left);
        let sequences = sequences.unwrap_or(1);
        let left = left.saturating_sub(small.needs(Per::Sequence, sequences));
        Ok((small.fits(Per::Position, left) / PAGE, sequences))
    }

    /// The bytes that the cache can have, if the device has its own memory.
    fn memory_left(&self, decoder: &Decoder, small: &Cache) -> Result<Option<usize>> {
        let device = decoder.device();
        // A model that ran here before may have left some.
        device.release_memory()?;
        let Some(before) = device.memory()? else {
            return Ok(None);
        };
        // What is taken since then, also if it is not used anymore
        let taken = || -> Result<usize> {
            device.synchronize()?;
            let now = device.memory()?.map_or(0, |memory| memory.free);
            Ok(before.free.saturating_sub(now))
        };
        let (mut for_pictures, mut for_vectors) = (0, 0);
        if let Some(cut) = decoder.cut() {
            let most = cut.most_groups();
            let patches = cut.empty(most.min(PICTURE_TOKENS));
            let vectors = decoder.look(&patches)?;
            let times = most.div_ceil(patches.groups());
            let most_taken = taken()?;
            for_vectors = vectors.len() * vectors.dtype().size() * times;
            drop(vectors);
            device.release_memory()?;
            // Kernels stay, and don't grow with the picture.
            let kernels = taken()?;
            for_pictures = kernels + most_taken.saturating_sub(kernels) * times;
        }
        // The largest step shows how much memory the model needs while it runs. What
        // it calculates does not matter, so one page is enough.
        let count = self.step_tokens;
        let sequence = nn::Sequence {
            pages: vec![0; count.div_ceil(PAGE)],
            cached: 0,
            new: count,
            ..Default::default()
        };
        let tokens = Tensor::from_slice(&vec![0; count], [count], device)?;
        let rows = decoder.forward(&tokens, &Pages::new(PAGE, &[sequence], device)?, small)?;
        let last = Tensor::from_slice(&vec![0; self.requests], [self.requests], device)?;
        decoder.scores(&embedding(&last, &rows)?)?;

        // A picture is turned into vectors before a step, never at the same time. If the memory of
        // one is in the way of the other, `nn` gives it back.
        let needs = taken()?.max(for_pictures) + for_vectors;
        let keep = before.total as f64 * f64::from(1.0 - self.memory);
        Ok(Some(before.free.saturating_sub(keep as usize + needs)))
    }
}
