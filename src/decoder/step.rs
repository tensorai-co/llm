//! What goes through the layers in one step.

use std::cell::{OnceCell, RefCell};

use nn::{Device, Pages, RmsNorm, Sequence, Tensor, add, add_rms_norm};

use super::LayerCache;

/// What all layers get in one step.
pub(crate) struct Step<'a> {
    pub pages: &'a Pages,
    /// Of all layers, because some read what another one has written
    pub caches: &'a [Vec<LayerCache>],
    /// See [`Extra`]
    pub extra: Option<&'a Tensor>,
    /// What a layer leaves for later ones, in models where they need it
    pub left: RefCell<Option<Tensor>>,
    /// See [`Decoder::forward_ahead`]
    pub ahead: bool,
    /// The same step for layers that do several things for each token, one after the other.
    /// See [`Step::several`]
    pub several: OnceCell<Pages>,
}

impl Step<'_> {
    /// Describes this step as if each token was `count` of them. All layers have to use the
    /// same number.
    pub fn several(&self, count: usize) -> nn::Result<&Pages> {
        if let Some(pages) = self.several.get() {
            return Ok(pages);
        }
        let longer = |sequence: &Sequence| Sequence {
            pages: sequence.pages.clone(),
            cached: sequence.cached * count,
            new: sequence.new * count,
            state: sequence.state,
            sees_ahead: sequence.sees_ahead,
        };
        let sequences: Vec<_> = self.pages.sequences().iter().map(longer).collect();
        let device = self.pages.slots().device();
        let pages = Pages::new(self.pages.page_length() * count, &sequences, device)?;
        Ok(self.several.get_or_init(|| pages))
    }
}

/// What goes from one part of a model to the next: a tensor, and what the last part adds to
/// it. Most parts begin with a norm, and adding both at the same time is faster.
pub(crate) struct Sum {
    x: Tensor,
    added: Option<Tensor>,
}

impl Sum {
    pub fn new(x: Tensor, added: Tensor) -> Self {
        let added = Some(added);
        Self { x, added }
    }

    pub fn tensor(self) -> nn::Result<Tensor> {
        match &self.added {
            Some(added) => add(&self.x, added),
            None => Ok(self.x),
        }
    }

    /// The same on another device
    pub fn moved_to(self, device: &Device) -> nn::Result<Self> {
        if self.x.device() == device {
            return Ok(self);
        }
        Ok(self.tensor()?.to_device(device)?.into())
    }

    /// The tensor, and the same after `norm`.
    pub fn normalized(self, norm: &RmsNorm) -> nn::Result<(Tensor, Tensor)> {
        if let Some(added) = &self.added {
            return add_rms_norm(&self.x, added, norm);
        }
        let y = norm.forward(&self.x)?;
        Ok((self.x, y))
    }
}

impl From<Tensor> for Sum {
    fn from(x: Tensor) -> Self {
        Self { x, added: None }
    }
}
