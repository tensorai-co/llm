use std::{cell::RefCell, collections::BTreeSet, path::Path};

use nn::{DType, Device, Linear, RmsNorm, Tensor};
use safetensors::{Checkpoint, Dtype};

use crate::{Error, Result};

/// The weights of a model, copied to the device one by one.
pub(crate) struct Weights<'a> {
    files: Checkpoint,
    device: &'a Device,
    dtype: DType,
    unused: RefCell<BTreeSet<String>>,
}

impl<'a> Weights<'a> {
    pub fn open(folder: &Path, dtype: DType, device: &'a Device) -> Result<Self> {
        let files = Checkpoint::open(folder)?;
        let unused = files.tensors().map(|(name, _)| name.to_owned()).collect();
        Ok(Self {
            files,
            device,
            dtype,
            unused: RefCell::new(unused),
        })
    }

    pub fn device(&self) -> &Device {
        self.device
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// A weight, converted to the type the model runs in.
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let missing = || Error::Weight(format!("the weight `{name}` is missing"));
        let info = self.files.get(name).ok_or_else(missing)?;
        if info.shape != shape {
            let found = &info.shape;
            return Err(Error::Weight(format!(
                "the weight `{name}` has the shape {found:?}, but config.json says {shape:?}"
            )));
        }
        let stored = match info.dtype {
            Dtype::F32 => DType::F32,
            Dtype::F16 => DType::F16,
            Dtype::BF16 => DType::BF16,
            other => {
                let message = format!("the weight `{name}` has the type {other}");
                return Err(Error::Weight(format!("{message}, which is not supported")));
            }
        };
        let bytes = self.files.read(name)?;
        self.ignore(name);
        Ok(Tensor::from_bytes(&bytes, stored, shape, self.device)?.cast(self.dtype)?)
    }

    /// `[out, in]` values in `{name}.weight`.
    pub fn linear(&self, name: &str, out: usize, r#in: usize) -> Result<Linear> {
        let weight = self.tensor(&format!("{name}.weight"), &[out, r#in])?;
        Ok(Linear::new(weight, None))
    }

    pub fn rms_norm(&self, name: &str, size: usize, eps: f32) -> Result<RmsNorm> {
        let weight = self.tensor(&format!("{name}.weight"), &[size])?;
        Ok(RmsNorm::new(weight, eps))
    }

    /// For weights that may be in the file, but have no effect.
    pub fn ignore(&self, name: &str) {
        self.unused.borrow_mut().remove(name);
    }

    /// Fails if there is a weight that nothing has asked for.
    pub fn finish(self) -> Result<()> {
        let unused = self.unused.into_inner();
        let Some(first) = unused.first() else {
            return Ok(());
        };
        let count = unused.len();
        Err(Error::Weight(format!(
            "the model does not use {count} of the weights, such as `{first}`"
        )))
    }
}
