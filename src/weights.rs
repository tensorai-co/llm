use std::{cell::RefCell, collections::BTreeSet, path::Path};

use nn::{DType, Device, Format, Linear, Quantized, RmsNorm, Tensor, Weight};
use safetensors::{Checkpoint, Dtype};

use crate::{Error, Result};

/// The weights of a model, copied to the device one by one.
pub(crate) struct Weights<'a> {
    files: Checkpoint,
    device: &'a Device,
    dtype: DType,
    /// The blocks that share a scale in FP8 weights
    fp8: Option<[usize; 2]>,
    unused: RefCell<BTreeSet<String>>,
}

impl<'a> Weights<'a> {
    pub fn open(
        folder: &Path,
        dtype: DType,
        fp8: Option<[usize; 2]>,
        device: &'a Device,
    ) -> Result<Self> {
        let files = Checkpoint::open(folder)?;
        let unused = files.tensors().map(|(name, _)| name.to_owned()).collect();
        Ok(Self {
            files,
            device,
            dtype,
            fp8,
            unused: RefCell::new(unused),
        })
    }

    pub fn device(&self) -> &Device {
        self.device
    }

    /// The type the model runs in.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// Several weights of the same shape and type, as they are in the file, one
    /// after the other.
    fn read<S: AsRef<str>>(&self, names: &[S], shape: &[usize]) -> Result<(Vec<u8>, Dtype)> {
        let (mut bytes, mut dtype) = (Vec::new(), None);
        for name in names {
            let name = name.as_ref();
            let missing = || Error::Weight(format!("the weight `{name}` is missing"));
            let info = self.files.get(name).ok_or_else(missing)?;
            if info.shape != shape {
                let found = &info.shape;
                return Err(Error::Weight(format!(
                    "the weight `{name}` has the shape {found:?}, but config.json says {shape:?}"
                )));
            }
            if *dtype.get_or_insert(info.dtype) != info.dtype {
                return Err(unsupported(name, info.dtype));
            }
            let start = bytes.len();
            if start == 0 {
                bytes.reserve_exact(info.byte_len() as usize * names.len());
            }
            bytes.resize(start + info.byte_len() as usize, 0);
            self.files.read_into(name, &mut bytes[start..])?;
            self.ignore(name);
        }
        let dtype = dtype.ok_or_else(|| Error::Weight("there are no weights to read".into()))?;
        Ok((bytes, dtype))
    }

    /// A weight, converted to the type the model runs in.
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        let (bytes, dtype) = self.read(&[name], shape)?;
        let stored = float(dtype).ok_or_else(|| unsupported(name, dtype))?;
        Ok(Tensor::from_bytes(&bytes, stored, shape, self.device)?.cast(self.dtype)?)
    }

    /// A weight of one-byte integers.
    pub fn bytes(&self, name: &str, shape: &[usize]) -> Result<Vec<u8>> {
        match self.read(&[name], shape)? {
            (bytes, Dtype::U8) => Ok(bytes),
            (_, dtype) => Err(unsupported(name, dtype)),
        }
    }

    /// `[out, in]` values in each of `{name}.weight`, as one weight of
    /// `[names, out, in]`. FP8 stays small.
    pub fn stack(&self, names: &[String], out: usize, r#in: usize) -> Result<Weight> {
        self.matrix(names, &[names.len()], out, r#in)
    }

    /// `[out, in]` values in `{name}.weight`, and `{name}.bias` if there is one.
    /// FP8 stays small.
    pub fn linear(&self, name: &str, out: usize, r#in: usize, bias: bool) -> Result<Linear> {
        let weight = self.matrix(&[name.to_owned()], &[], out, r#in)?;
        let bias = bias.then(|| self.tensor(&format!("{name}.bias"), &[out]));
        Ok(Linear::new(weight, bias.transpose()?))
    }

    fn matrix(&self, names: &[String], first: &[usize], out: usize, r#in: usize) -> Result<Weight> {
        let names: Vec<_> = names.iter().map(|name| format!("{name}.weight")).collect();
        let shape = [first, &[out, r#in]].concat();
        let (bytes, dtype) = self.read(&names, &[out, r#in])?;
        if let Some(stored) = float(dtype) {
            let values = Tensor::from_bytes(&bytes, stored, shape, self.device)?;
            return Ok(values.cast(self.dtype)?.into());
        }
        let (Some(block), Dtype::F8_E4M3) = (self.fp8, dtype) else {
            return Err(unsupported(&names[0], dtype));
        };
        if block.contains(&0) {
            return Err(Error::Config("`weight_block_size` cannot be 0".into()));
        }
        let codes = Tensor::from_bytes(&bytes, DType::F8E4M3, shape, self.device)?;
        let names: Vec<_> = names
            .iter()
            .map(|name| format!("{name}_scale_inv"))
            .collect();
        let blocks = [out.div_ceil(block[0]), r#in.div_ceil(block[1])];
        let (bytes, dtype) = self.read(&names, &blocks)?;
        let stored = float(dtype).ok_or_else(|| unsupported(&names[0], dtype))?;
        let blocks = [first, &blocks].concat();
        let scales = Tensor::from_bytes(&bytes, stored, blocks, self.device)?;
        Ok(Quantized::new(Format::F8E4M3, codes, scales, block)?.into())
    }

    /// `size` values in `{name}.weight`.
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

fn float(dtype: Dtype) -> Option<DType> {
    match dtype {
        Dtype::F32 => Some(DType::F32),
        Dtype::F16 => Some(DType::F16),
        Dtype::BF16 => Some(DType::BF16),
        _ => None,
    }
}

fn unsupported(name: &str, dtype: Dtype) -> Error {
    Error::Weight(format!(
        "the weight `{name}` has the type {dtype}, which is not supported here"
    ))
}
