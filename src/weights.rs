use std::{cell::RefCell, collections::BTreeSet, ops::Range, path::Path};

use nn::{DType, Device, Format, Linear, Quantized, RmsNorm, Tensor, Weight, affine};
use safetensors::{Checkpoint, Dtype};

use crate::{Error, Result, config::Norm};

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

    /// The name of a weight in the files. The text part of a larger model has a name
    /// of its own there.
    fn place(&self, name: &str) -> String {
        if let Some(rest) = name.strip_prefix("model.") {
            let nested = format!("model.language_model.{rest}");
            if self.files.get(&nested).is_some() {
                return nested;
            }
        }
        name.to_owned()
    }

    /// Whether the files have this weight.
    pub fn has(&self, name: &str) -> bool {
        self.files.get(&self.place(name)).is_some()
    }

    /// Several weights of the same type, as they are in the file, one after the
    /// other.
    fn read(&self, weights: &[(String, Vec<usize>)]) -> Result<(Vec<u8>, Dtype)> {
        let (mut bytes, mut dtype) = (Vec::new(), None);
        for (name, shape) in weights {
            let missing = || Error::Weight(format!("the weight `{name}` is missing"));
            let place = self.place(name);
            let info = self.files.get(&place).ok_or_else(missing)?;
            if info.shape != *shape {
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
                bytes.reserve_exact(info.byte_len() as usize * weights.len());
            }
            bytes.resize(start + info.byte_len() as usize, 0);
            self.files.read_into(&place, &mut bytes[start..])?;
            self.ignore(&place);
        }
        let dtype = dtype.ok_or_else(|| Error::Weight("there are no weights to read".into()))?;
        Ok((bytes, dtype))
    }

    /// A weight, converted to the type the model runs in.
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        self.tensor_as(name, shape, self.dtype)
    }

    /// A weight, converted to a type.
    pub fn tensor_as(&self, name: &str, shape: &[usize], dtype: DType) -> Result<Tensor> {
        let (bytes, found) = self.read(&[(name.to_owned(), shape.to_vec())])?;
        let stored = float(found).ok_or_else(|| unsupported(name, found))?;
        Ok(Tensor::from_bytes(&bytes, stored, shape, self.device)?.cast(dtype)?)
    }

    /// A weight of one-byte integers.
    pub fn bytes(&self, name: &str, shape: &[usize]) -> Result<Vec<u8>> {
        match self.read(&[(name.to_owned(), shape.to_vec())])? {
            (bytes, Dtype::U8) => Ok(bytes),
            (_, dtype) => Err(unsupported(name, dtype)),
        }
    }

    /// `[out, in]` values in each of `{name}.weight`, as one weight of
    /// `[names, out, in]`. FP8 stays small.
    pub fn stack(&self, names: &[String], out: usize, r#in: usize) -> Result<Weight> {
        let parts: Vec<_> = names.iter().map(|name| (name.clone(), out)).collect();
        self.stack_joined(&parts, names.len(), r#in)
    }

    /// The same for matrices that consist of several weights each, as in
    /// [`joined`](Self::joined).
    pub fn stack_joined(
        &self,
        parts: &[(String, usize)],
        count: usize,
        r#in: usize,
    ) -> Result<Weight> {
        self.matrix(parts, &[count], r#in, None)
    }

    /// A linear layer without a bias, with its outputs in another order. The new
    /// first outputs are those of the first range, and so on.
    pub fn reordered(&self, name: &str, order: &[Range<usize>], r#in: usize) -> Result<Linear> {
        let out = order.iter().map(ExactSizeIterator::len).sum();
        let weight = self.matrix(&[(name.to_owned(), out)], &[], r#in, Some(order))?;
        Ok(Linear::new(weight, None))
    }

    /// `[out, in]` values in `{name}.weight`, and `{name}.bias` if there is one.
    /// FP8 stays small.
    pub fn linear(&self, name: &str, out: usize, r#in: usize, bias: bool) -> Result<Linear> {
        self.joined(&[(name.to_owned(), out)], r#in, bias)
    }

    /// Several layers with the same input, given by their names and the sizes of
    /// their outputs. As one layer, which gives all outputs next to each other, they
    /// are faster.
    pub fn joined(&self, parts: &[(String, usize)], r#in: usize, bias: bool) -> Result<Linear> {
        let weight = self.matrix(parts, &[], r#in, None)?;
        if !bias {
            return Ok(Linear::new(weight, None));
        }
        let shapes = parts
            .iter()
            .map(|(name, out)| (format!("{name}.bias"), vec![*out]));
        let shapes: Vec<_> = shapes.collect();
        let (bytes, dtype) = self.read(&shapes)?;
        let stored = float(dtype).ok_or_else(|| unsupported(&shapes[0].0, dtype))?;
        let out = parts.iter().map(|(_, out)| out).sum::<usize>();
        let bias = Tensor::from_bytes(&bytes, stored, [out], self.device)?;
        Ok(Linear::new(weight, Some(bias.cast(self.dtype)?)))
    }

    /// The matrices of all parts. With `first`, they become a stack of this many,
    /// and without it one long matrix, which can have its rows in another order.
    fn matrix(
        &self,
        parts: &[(String, usize)],
        first: &[usize],
        r#in: usize,
        order: Option<&[Range<usize>]>,
    ) -> Result<Weight> {
        // The shape of everything, with this many rows for each part
        let whole = |rows: &[usize], columns| {
            let count = rows.iter().sum::<usize>() / first.iter().product::<usize>();
            [first, &[count, columns]].concat()
        };
        let rows: Vec<_> = parts.iter().map(|(_, out)| *out).collect();
        let shapes = parts
            .iter()
            .map(|(name, out)| (format!("{name}.weight"), vec![*out, r#in]));
        let shapes: Vec<_> = shapes.collect();
        let shape = whole(&rows, r#in);
        let (mut bytes, dtype) = self.read(&shapes)?;
        if let Some(order) = order {
            bytes = reorder(&bytes, rows.iter().sum(), order.iter().cloned());
        }
        if let Some(stored) = float(dtype) {
            let values = Tensor::from_bytes(&bytes, stored, shape, self.device)?;
            return Ok(values.cast(self.dtype)?.into());
        }
        let (Some(block), Dtype::F8_E4M3) = (self.fp8, dtype) else {
            return Err(unsupported(&shapes[0].0, dtype));
        };
        if block.contains(&0) {
            return Err(Error::Config("`weight_block_size` cannot be 0".into()));
        }
        let codes = Tensor::from_bytes(&bytes, DType::F8E4M3, shape, self.device)?;
        // Only the last part of each matrix can end inside of a block.
        let each = parts.len() / first.iter().product::<usize>().max(1);
        let is_torn = |rows: &[usize]| rows[..rows.len() - 1].iter().any(|out| out % block[0] != 0);
        let mut moved = order.into_iter().flatten();
        let is_moved_apart = moved.any(|r| r.start % block[0] != 0 || r.end % block[0] != 0);
        if is_moved_apart || rows.chunks_exact(each.max(1)).any(is_torn) {
            let message = "`weight_block_size` does not fit the sizes of the layers";
            return Err(Error::Config(message.into()));
        }
        let blocks: Vec<_> = rows.iter().map(|out| out.div_ceil(block[0])).collect();
        let columns = r#in.div_ceil(block[1]);
        let shapes = parts.iter().zip(&blocks);
        let shapes = shapes
            .map(|((name, _), rows)| (format!("{name}.weight_scale_inv"), vec![*rows, columns]));
        let shapes: Vec<_> = shapes.collect();
        let (mut bytes, dtype) = self.read(&shapes)?;
        let stored = float(dtype).ok_or_else(|| unsupported(&shapes[0].0, dtype))?;
        if let Some(order) = order {
            // The blocks move with their rows.
            let order = order.iter().map(|r| r.start / block[0]..r.end / block[0]);
            bytes = reorder(&bytes, blocks.iter().sum(), order);
        }
        let blocks = whole(&blocks, columns);
        let scales = Tensor::from_bytes(&bytes, stored, blocks, self.device)?;
        Ok(Quantized::new(Format::F8E4M3, codes, scales, block)?.into())
    }

    /// `size` values in `{name}.weight`.
    pub fn rms_norm(&self, name: &str, size: usize, norm: Norm) -> Result<RmsNorm> {
        let name = format!("{name}.weight");
        let weight = if norm.from_one {
            // `BF16` has too few digits for the sum.
            affine(&self.tensor_as(&name, &[size], DType::F32)?, 1.0, 1.0)?
        } else {
            self.tensor(&name, &[size])?
        };
        Ok(RmsNorm::new(weight, norm.eps))
    }

    /// For weights that may be in the file, but have no effect.
    pub fn ignore(&self, name: &str) {
        self.unused.borrow_mut().remove(name);
    }

    /// For parts of a larger model that have nothing to do with the next token.
    pub fn ignore_parts(&self, starts: &[&str]) {
        let is_ignored = |name: &String| starts.iter().any(|start| name.starts_with(start));
        self.unused.borrow_mut().retain(|name| !is_ignored(name));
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

/// Puts rows of the same size in another order.
fn reorder(bytes: &[u8], rows: usize, order: impl Iterator<Item = Range<usize>>) -> Vec<u8> {
    let size = bytes.len() / rows.max(1);
    let ranges = order.map(|range| &bytes[range.start * size..range.end * size]);
    ranges.collect::<Vec<_>>().concat()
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
