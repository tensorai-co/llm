//! What a model remembers about the tokens it has seen.

use nn::{Device, Tensor};

/// What fits into a cache, for all sequences together.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Room {
    pub positions: usize,
    pub sequences: usize,
}

/// What a layer needs more memory for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Per {
    /// For each position, as in attention
    Position,
    /// For each sequence, however long it is
    Sequence,
}

/// What one part of a layer remembers about earlier positions.
#[derive(Debug)]
pub(crate) struct LayerCache {
    pub per: Per,
    /// Keys and values, or whatever the layer needs
    pub parts: [Tensor; 2],
}

/// What a [`Decoder`] remembers about the tokens it has seen.
///
/// Several sequences can share one cache. [`nn::Pages`] says which part belongs
/// to which sequence.
#[derive(Debug)]
pub struct Cache {
    pub(super) layers: Vec<Vec<LayerCache>>,
    pub(super) room: Room,
}

impl Cache {
    /// How many positions fit, for all sequences together.
    pub fn positions(&self) -> usize {
        self.room.positions
    }

    /// How many sequences fit, if some layers keep a state for each of them.
    /// Otherwise there is no limit.
    pub fn sequences(&self) -> Option<usize> {
        let mut layers = self.layers.iter().flatten();
        let has_states = layers.any(|layer| layer.per == Per::Sequence);
        has_states.then_some(self.room.sequences)
    }

    /// The bytes that each part needs for one position or one sequence.
    fn sizes(&self, per: Per, device: &Device) -> impl Iterator<Item = usize> + Clone {
        let count = match per {
            Per::Position => self.room.positions,
            Per::Sequence => self.room.sequences,
        };
        let layers = self
            .layers
            .iter()
            .flatten()
            .filter(move |layer| layer.per == per);
        let parts = layers.flat_map(|layer| &layer.parts);
        let parts = parts.filter(move |x| x.device() == device);
        parts.map(move |x| x.len() * x.dtype().size() / count.max(1))
    }

    /// How many positions or sequences a cache of this kind can have, if each device has this
    /// many bytes. The one with the least room decides.
    pub(crate) fn fits(&self, per: Per, left: &[(Device, usize)]) -> usize {
        let fits = left
            .iter()
            .filter_map(|(device, bytes)| self.fits_on(per, device, *bytes));
        fits.min().unwrap_or(0)
    }

    /// The same for one device, or `None` if it has nothing of this kind.
    fn fits_on(&self, per: Per, device: &Device, bytes: usize) -> Option<usize> {
        let sizes = self.sizes(per, device).filter(|&size| size > 0);
        let all: usize = sizes.clone().sum();
        // This finds the largest cache that wastes nothing.
        let round = |bytes: usize| bytes - bytes % block(bytes);
        let fits = |size: usize| round((bytes as f64 / all as f64 * size as f64) as usize) / size;
        sizes.map(fits).min()
    }

    /// The bytes that a cache of this kind needs on a device for this many.
    pub(crate) fn needs(&self, per: Per, device: &Device, count: usize) -> usize {
        let needs = |size: usize| (size * count).next_multiple_of(block(size * count));
        self.sizes(per, device).map(needs).sum()
    }
}

/// `nn` keeps large blocks in sizes that are 16 to a power of two. This is the step
/// between them.
fn block(bytes: usize) -> usize {
    (bytes.next_power_of_two() / 16).max(512)
}
