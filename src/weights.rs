use std::{cell::RefCell, collections::BTreeSet, ops::Range, path::Path};

use nn::{DType, Device, Format, Linear, Quantized, RmsNorm, Tensor, Weight, affine};
use safetensors::{Checkpoint, Dtype};

use crate::{
    Error, Result,
    config::{Fp8, Norm},
};

/// The weights of a model, copied to the device one by one.
pub(crate) struct Weights<'a> {
    files: Checkpoint,
    device: &'a Device,
    dtype: DType,
    /// Which values share a scale in FP8 weights
    fp8: Option<Fp8>,
    unused: RefCell<BTreeSet<String>>,
    /// How names start here, and how they start in the files
    renamed: RefCell<Vec<(&'static str, &'static str)>>,
}

impl<'a> Weights<'a> {
    pub fn open(folder: &Path, dtype: DType, fp8: Option<Fp8>, device: &'a Device) -> Result<Self> {
        let files = Checkpoint::open(folder)?;
        // NVIDIA has these for a cache in 8 bits. Here, it has the type the model runs in.
        let is_for_cache = |name: &str| name.ends_with(".k_scale") || name.ends_with(".v_scale");
        let names = files.tensors().map(|(name, _)| name);
        let unused = names.filter(|name| !is_for_cache(name)).map(str::to_owned);
        let unused = unused.collect();
        Ok(Self {
            files,
            device,
            dtype,
            fp8,
            unused: RefCell::new(unused),
            renamed: RefCell::default(),
        })
    }

    pub fn device(&self) -> &Device {
        self.device
    }

    /// The type the model runs in.
    pub fn dtype(&self) -> DType {
        self.dtype
    }

    /// For files with other names. Each pair is a part of the names here, and in the files.
    /// Several pairs can apply to one name.
    pub fn rename(&self, parts: &[(&'static str, &'static str)]) {
        self.renamed.borrow_mut().extend(parts);
    }

    /// The name of a weight in the files. The text part of a larger model has a name
    /// of its own there.
    fn place(&self, name: &str) -> String {
        let renamed = self.renamed.borrow();
        let rename = |name: String, (from, to): &(&str, &str)| name.replace(from, to);
        let renamed = renamed.iter().fold(name.to_owned(), rename);
        if self.files.get(&renamed).is_some() {
            return renamed;
        }
        let after = |rest| format!("model.language_model.{rest}");
        let inside = name.strip_prefix("model.").map(after);
        // An older form
        let before = Some(format!("language_model.{name}"));
        let mut places = [inside, before].into_iter().flatten();
        let place = places.find(|place| self.files.get(place).is_some());
        place.unwrap_or_else(|| name.to_owned())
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

    /// `shape` values in `{name}.weight` or `{name}`, which are a stack of matrices. FP8
    /// stays small if each row has a scale.
    pub fn whole_stack(&self, name: &str, shape: [usize; 3]) -> Result<Weight> {
        let [count, rows, columns] = shape;
        let long = format!("{name}.weight");
        let place = if self.has(&long) { &long } else { name };
        let (bytes, dtype) = self.read(&[(place.to_owned(), shape.to_vec())])?;
        if let Some(stored) = float(dtype) {
            let values = Tensor::from_bytes(&bytes, stored, shape, self.device)?;
            return Ok(values.cast(self.dtype)?.into());
        }
        if (self.fp8, dtype) != (Some(Fp8::Row), Dtype::F8_E4M3) {
            return Err(unsupported(place, dtype));
        }
        let codes = Tensor::from_bytes(&bytes, DType::F8E4M3, shape, self.device)?;
        let (name, shape) = (format!("{name}.weight_scale"), [count, rows, 1]);
        let (bytes, dtype) = self.read(&[(name.clone(), shape.to_vec())])?;
        let stored = float(dtype).ok_or_else(|| unsupported(&name, dtype))?;
        let scales = Tensor::from_bytes(&bytes, stored, shape, self.device)?;
        Ok(Quantized::new(Format::F8E4M3, codes, scales, [1, columns])?
            .prepare()?
            .into())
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
        let (Some(fp8), Dtype::F8_E4M3) = (self.fp8, dtype) else {
            return Err(unsupported(&shapes[0].0, dtype));
        };
        let block = match fp8 {
            Fp8::Block(block) => block,
            Fp8::Row | Fp8::Matrix => [1, r#in],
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
        let shapes = shapes.map(|((name, _), rows)| {
            // Both names are for what the codes are multiplied with.
            let mut name = format!("{name}.weight_scale");
            if !self.has(&name) {
                name += "_inv";
            }
            let shape = match fp8 {
                Fp8::Block(_) | Fp8::Row => vec![*rows, columns],
                Fp8::Matrix => vec![],
            };
            (name, shape)
        });
        let shapes: Vec<_> = shapes.collect();
        let (mut bytes, dtype) = self.read(&shapes)?;
        let stored = float(dtype).ok_or_else(|| unsupported(&shapes[0].0, dtype))?;
        if fp8 == Fp8::Matrix {
            // One scale for each row is easier to put together.
            let scales = bytes.chunks_exact(stored.size()).zip(&rows);
            bytes = scales
                .flat_map(|(scale, &rows)| scale.repeat(rows))
                .collect();
            for (name, _) in parts {
                // For inputs, which stay as they are
                for scale in ["activation_scale", "input_scale"] {
                    self.ignore(&self.place(&format!("{name}.{scale}")));
                }
            }
        }
        if let Some(order) = order {
            // The blocks move with their rows.
            let order = order.iter().map(|r| r.start / block[0]..r.end / block[0]);
            bytes = reorder(&bytes, blocks.iter().sum(), order);
        }
        let blocks = whole(&blocks, columns);
        let scales = Tensor::from_bytes(&bytes, stored, blocks, self.device)?;
        Ok(Quantized::new(Format::F8E4M3, codes, scales, block)?
            .prepare()?
            .into())
    }

    /// For `nn::causal_conv1d`, which needs `[window, channels]`. The files have the
    /// positions of each channel next to each other. Each part has a number of channels.
    pub fn convolution(&self, parts: &[(String, usize)], window: usize) -> Result<Tensor> {
        let channels = parts.iter().map(|(_, channels)| channels).sum();
        let whole = |(name, channels): &(String, usize)| {
            (format!("{name}.weight"), vec![*channels, 1, window])
        };
        let shapes: Vec<_> = parts.iter().map(whole).collect();
        let (bytes, dtype) = self.read(&shapes)?;
        let stored = float(dtype).ok_or_else(|| unsupported(&shapes[0].0, dtype))?;
        let weight = Tensor::from_bytes(&bytes, stored, [channels, window], self.device)?;
        let weight = weight.cast(self.dtype)?.transpose(0, 1)?;
        let packed = Tensor::zeros([window, channels], self.dtype, self.device)?;
        packed.copy_from(&weight)?;
        Ok(packed)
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

    /// The same for `{name}.weight`, wherever it is.
    pub fn ignore_weight(&self, name: &str) {
        self.ignore(&self.place(&format!("{name}.weight")));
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
