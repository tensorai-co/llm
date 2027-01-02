//! How much memory a model leaves for the cache.

use nn::{Device, Memory, Pages, Tensor, embedding};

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
            return Ok((small.fits(Per::Position, &left) / PAGE, self.requests));
        }
        // What is left on each device after another part of the cache
        let after = |per, count| -> Vec<_> {
            let after = |(device, bytes): &(Device, usize)| {
                let needs = small.needs(per, device, count);
                (device.clone(), bytes.saturating_sub(needs))
            };
            left.iter().map(after).collect()
        };
        if let Some(pages) = pages {
            let left = after(Per::Position, pages * PAGE);
            let sequences = small.fits(Per::Sequence, &left).min(self.requests);
            return Ok((pages, sequences));
        }
        let has_room = |count| {
            left.iter().all(|(device, bytes)| {
                let states = small.needs(Per::Sequence, device, count);
                let positions = small.needs(Per::Position, device, count * REQUEST_TOKENS);
                states + positions <= *bytes
            })
        };
        let sequences = (1..=self.requests).rev().find(|&count| has_room(count));
        let sequences = sequences.unwrap_or(1);
        let left = after(Per::Sequence, sequences);
        Ok((small.fits(Per::Position, &left) / PAGE, sequences))
    }

    /// The bytes that the cache can have on each device, if they have their own memory.
    fn memory_left(
        &self,
        decoder: &Decoder,
        small: &Cache,
    ) -> Result<Option<Vec<(Device, usize)>>> {
        let device = decoder.device();
        let mut devices = Vec::new();
        for device in decoder.devices() {
            // A model that ran here before may have left some.
            device.release_memory()?;
            let Some(before) = device.memory()? else {
                return Ok(None);
            };
            devices.push((device, before));
        }
        // What is taken since then, also if it is not used anymore
        let taken = |(device, before): &(&Device, Memory)| -> Result<usize> {
            device.synchronize()?;
            let now = device.memory()?.map_or(0, |memory| memory.free);
            Ok(before.free.saturating_sub(now))
        };
        // Only the main device looks at pictures.
        let main = &devices[0];
        let (mut for_pictures, mut for_vectors) = (0, 0);
        if let Some(cut) = decoder.cut() {
            let most = cut.most_groups();
            let patches = cut.empty(most.min(PICTURE_TOKENS));
            let vectors = decoder.look(&patches)?;
            let times = most.div_ceil(patches.groups());
            let most_taken = taken(main)?;
            for_vectors = vectors.len() * vectors.dtype().size() * times;
            drop(vectors);
            device.release_memory()?;
            // Kernels stay, and don't grow with the picture.
            let kernels = taken(main)?;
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

        let left = devices.iter().enumerate().map(|(index, both)| {
            let (device, before) = both;
            let mut needs = taken(both)?;
            if index == 0 {
                // A picture is turned into vectors before a step, never at the same time. If the
                // memory of one is in the way of the other, `nn` gives it back.
                needs = needs.max(for_pictures) + for_vectors;
            }
            let keep = before.total as f64 * f64::from(1.0 - self.memory);
            let left = before.free.saturating_sub(keep as usize + needs);
            Ok(((*device).clone(), left))
        });
        left.collect::<Result<_>>().map(Some)
    }
}
