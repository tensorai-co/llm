use nn::add;

use super::Attention;
use crate::decoder::{AnyNorm, FeedForward, Layer, LayerCache, Mixer, Room, Step, Sum};

/// A layer where attention and the feed-forward part both get the same, as Cohere has it.
pub(crate) struct SideBySide {
    pub norm: AnyNorm,
    pub attention: Attention,
    pub feed_forward: Box<dyn FeedForward>,
}

impl Layer for SideBySide {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let (x, y) = self.norm.sum(x)?;
        let cache = &step.caches[index][0];
        let seen = self.attention.forward(&y, step.pages, cache)?;
        Ok(Sum::new(x, add(&seen, &self.feed_forward.forward(&y)?)?))
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        Ok(vec![self.attention.cache(room)?])
    }
}
