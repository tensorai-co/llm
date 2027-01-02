mod blocks;
mod four_bits;
mod gguf;
mod table;

use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    path::Path,
    sync::Arc,
};

use nn::{
    DType, Device, Embedding, Format, LayerNorm, Linear, Quantized, RmsNorm, Tensor, Weight,
    affine, exp, mul, rms_norm,
};
use safetensors::{Checkpoint, Dtype};

use crate::{
    Error, Result,
    config::{Compact, Norm},
    decoder::{AnyNorm, GatedNorm, GroupNorm, PLENTY, place},
};

pub(crate) use self::{
    four_bits::{BLOCK, four_bits},
    gguf::{Names, PictureNames},
    table::Table,
};

enum Files {
    Safetensors(Arc<Checkpoint>),
    Gguf(Box<gguf::File>),
}

/// The weights of a model, copied to the device one by one.
pub(crate) struct Weights<'a> {
    files: Files,
    /// The first one has everything besides the layers.
    devices: &'a [Device],
    /// Which of them gets what is read next
    current: Cell<usize>,
    dtype: DType,
    /// How weights with 8 bits or less are stored
    compact: Option<Compact>,
    unused: RefCell<BTreeSet<String>>,
    /// How names start here, and how they start in the files
    renamed: RefCell<Vec<(&'static str, &'static str)>>,
    /// See [`multiply_rows`](Self::multiply_rows)
    factors: RefCell<BTreeMap<String, Vec<f32>>>,
    /// See [`leave_in_files`](Self::leave_in_files)
    left: Cell<Option<&'static str>>,
    /// See [`number_layers`](Self::number_layers)
    numbers: RefCell<Vec<usize>>,
}

impl<'a> Weights<'a> {
    pub fn open(
        folder: &Path,
        dtype: DType,
        compact: Option<Compact>,
        devices: &'a [Device],
    ) -> Result<Self> {
        let files = Checkpoint::open(folder)?;
        // NVIDIA has these for a cache in 8 bits. Here, it has the type the model runs in.
        let is_for_cache = |name: &str| name.ends_with(".k_scale") || name.ends_with(".v_scale");
        let names = files.tensors().map(|(name, _)| name);
        let unused = names.filter(|name| !is_for_cache(name)).map(str::to_owned);
        let unused = unused.collect();
        Ok(Self {
            files: Files::Safetensors(files.into()),
            devices,
            current: Cell::new(0),
            dtype,
            compact,
            unused: RefCell::new(unused),
            renamed: RefCell::default(),
            factors: RefCell::default(),
            left: Cell::default(),
            numbers: RefCell::default(),
        })
    }

    /// Opens a GGUF file, or the first of several.
    pub fn open_gguf(
        path: &Path,
        names: &Names,
        dtype: DType,
        devices: &'a [Device],
    ) -> Result<Self> {
        Ok(Self::from_gguf(
            gguf::File::open(path, names)?,
            dtype,
            devices,
        ))
    }

    /// Opens a GGUF file with the part of a model that reads pictures.
    pub fn open_pictures(
        path: &Path,
        names: &PictureNames,
        dtype: DType,
        devices: &'a [Device],
    ) -> Result<Self> {
        let file = gguf::File::open_pictures(path, names)?;
        Ok(Self::from_gguf(file, dtype, devices))
    }

    fn from_gguf(file: gguf::File, dtype: DType, devices: &'a [Device]) -> Self {
        Self {
            unused: RefCell::new(file.names()),
            files: Files::Gguf(file.into()),
            devices,
            current: Cell::new(0),
            dtype,
            compact: None,
            renamed: RefCell::default(),
            factors: RefCell::default(),
            left: Cell::default(),
            numbers: RefCell::default(),
        }
    }

    /// Whether the weights are from a GGUF file. Some of them are stored after a part of
    /// the calculation.
    pub fn is_gguf(&self) -> bool {
        matches!(self.files, Files::Gguf(_))
    }

    /// Where the weights go that are read next
    pub fn device(&self) -> &'a Device {
        &self.devices[self.current.get()]
    }

    pub fn devices(&self) -> &'a [Device] {
        self.devices
    }

    /// The number of [`device`](Self::device)
    pub fn device_number(&self) -> usize {
        self.current.get()
    }

    /// Everything after this goes to the device with this number.
    pub fn go_to(&self, device: usize) {
        self.current.set(device);
    }

    /// Weights with this in their name never go to a device. See [`table`](Self::table).
    pub fn leave_in_files(&self, part: &'static str) {
        self.left.set(Some(part));
    }

    /// For files that count the layers in another way: which layer has the weights of each number
    /// there.
    pub fn number_layers(&self, numbers: Vec<usize>) {
        *self.numbers.borrow_mut() = numbers;
    }

    /// Chooses a device for each of `count` layers, by the sizes of their weights. Those in
    /// `together` get the same one.
    pub fn spread(&self, count: usize, together: Option<&Range<usize>>) -> Result<Vec<usize>> {
        /// What the cache can have in the end, with the usual settings of the engine
        const USABLE: f64 = 0.9;
        let (sizes, rest) = self.layer_sizes(count);
        // Some models have read their layers before, all on the first device.
        if self.devices.len() == 1 || sizes.iter().all(|&size| size == 0) {
            return Ok(vec![0; count]);
        }
        let mut free = Vec::new();
        for device in self.devices {
            // A model that ran here before may have left some.
            device.release_memory()?;
            let left = device.memory()?.map_or(PLENTY, |memory| {
                let kept = memory.total as f64 * (1.0 - USABLE);
                memory.free.saturating_sub(kept as usize)
            });
            free.push(left);
        }
        free[0] = free[0].saturating_sub(rest);
        place(&sizes, together, &free).ok_or_else(|| {
            let gb = |bytes: usize| bytes as f64 / 1e9;
            Error::Input(format!(
                "the layers need {:.1} GB, but the {} devices have only {:.1} GB for them",
                gb(sizes.iter().sum()),
                free.len(),
                gb(free.iter().sum())
            ))
        })
    }

    /// The bytes of each layer, and of everything else that was not read yet.
    fn layer_sizes(&self, count: usize) -> (Vec<usize>, usize) {
        let (mut sizes, mut rest) = (vec![0; count], 0);
        let renamed = self.renamed.borrow();
        let rename = |name: String, (from, to): &(&str, &str)| name.replace(from, to);
        let start = renamed.iter().fold("model.layers.0.".to_owned(), rename);
        let start = start.strip_suffix("0.").unwrap_or("model.layers.");
        for name in self.unused.borrow().iter() {
            if self.left.get().is_some_and(|part| name.contains(part)) {
                continue;
            }
            let bytes = self.bytes_of(name);
            // Larger models have the part for text inside of something else.
            let mut number = None;
            for start in [start, "model.layers.", "language_model.layers."] {
                number = number.or_else(|| {
                    let (_, rest) = name.split_once(start)?;
                    rest.split('.').next()?.parse::<usize>().ok()
                });
            }
            let numbers = self.numbers.borrow();
            let number = number.map(|number| numbers.get(number).copied().unwrap_or(number));
            match number.map(|number| sizes.get_mut(number)) {
                Some(Some(size)) => *size += bytes,
                // Later ones only guess several tokens at once, and nothing reads them.
                Some(None) => {}
                None => rest += bytes,
            }
        }
        (sizes, rest)
    }

    /// The bytes that a weight will need on the device
    fn bytes_of(&self, name: &str) -> usize {
        let Files::Safetensors(files) = &self.files else {
            let Files::Gguf(file) = &self.files else {
                return 0;
            };
            return file.bytes_of(name, self.dtype);
        };
        let Some(info) = files.get(name) else {
            return 0;
        };
        match float(info.dtype) {
            Some(_) => info.shape.iter().product::<usize>() * self.dtype.size(),
            None => info.byte_len() as usize,
        }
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
    /// of its own there. GGUF files always have the names from here.
    fn place(&self, name: &str) -> String {
        let Files::Safetensors(files) = &self.files else {
            return name.to_owned();
        };
        let renamed = self.renamed.borrow();
        let rename = |name: String, (from, to): &(&str, &str)| name.replace(from, to);
        let renamed = renamed.iter().fold(name.to_owned(), rename);
        if files.get(&renamed).is_some() {
            return renamed;
        }
        let inside = |name: &str| {
            let rest = name.strip_prefix("model.")?;
            Some(format!("model.language_model.{rest}"))
        };
        // The second one is an older form.
        let around = |name: &str| [inside(name), Some(format!("language_model.{name}"))];
        let mut places = [around(&renamed), around(name)]
            .into_iter()
            .flatten()
            .flatten();
        let place = places.find(|place| files.get(place).is_some());
        place.unwrap_or_else(|| name.to_owned())
    }

    /// Whether the files have this weight.
    pub fn has(&self, name: &str) -> bool {
        match &self.files {
            Files::Safetensors(files) => files.get(&self.place(name)).is_some(),
            Files::Gguf(file) => file.has(name),
        }
    }

    /// Several weights of the same type, as they are in the file, one after the
    /// other.
    fn read(&self, weights: &[(String, Vec<usize>)]) -> Result<(Vec<u8>, Dtype)> {
        let Files::Safetensors(files) = &self.files else {
            let name = weights.first().map_or("", |(name, _)| name);
            return Err(Error::Weight(format!(
                "the weight `{name}` cannot come from a GGUF file"
            )));
        };
        let (mut bytes, mut dtype) = (Vec::new(), None);
        for (name, shape) in weights {
            let missing = || Error::Weight(format!("the weight `{name}` is missing"));
            let place = self.place(name);
            let info = files.get(&place).ok_or_else(missing)?;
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
            files.read_into(&place, &mut bytes[start..])?;
            self.ignore(&place);
        }
        let dtype = dtype.ok_or_else(|| Error::Weight("there are no weights to read".into()))?;
        Ok((bytes, dtype))
    }

    /// Several weights, one after the other, as one tensor of plain values.
    fn values(
        &self,
        weights: &[(String, Vec<usize>)],
        shape: &[usize],
        dtype: DType,
    ) -> Result<Tensor> {
        let Files::Gguf(file) = &self.files else {
            let (bytes, found) = self.read(weights)?;
            let stored = float(found).ok_or_else(|| unsupported(&weights[0].0, found))?;
            return Ok(Tensor::from_bytes(&bytes, stored, shape, self.device())?.cast(dtype)?);
        };
        let mut values = Vec::new();
        for (name, shape) in weights {
            values.extend(file.values(name, shape)?);
            self.ignore(name);
        }
        Ok(Tensor::from_slice(&values, shape, self.device())?.cast(dtype)?)
    }

    /// A weight, converted to the type the model runs in.
    pub fn tensor(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        self.tensor_as(name, shape, self.dtype)
    }

    /// A weight, converted to a type.
    pub fn tensor_as(&self, name: &str, shape: &[usize], dtype: DType) -> Result<Tensor> {
        self.values(&[(name.to_owned(), shape.to_vec())], shape, dtype)
    }

    /// `size` values in `F32`. Some files have them as a matrix with one row.
    pub fn row(&self, name: &str, size: usize) -> Result<Tensor> {
        let is_matrix = match &self.files {
            Files::Safetensors(files) => {
                let info = files.get(&self.place(name));
                info.is_some_and(|info| info.shape.len() == 2)
            }
            Files::Gguf(_) => false,
        };
        let stored = if is_matrix { vec![1, size] } else { vec![size] };
        self.values(&[(name.to_owned(), stored)], &[size], DType::F32)
    }

    /// A weight that is a single number.
    pub fn number(&self, name: &str) -> Result<f32> {
        if let Files::Gguf(file) = &self.files {
            if let Some(number) = file.number(name) {
                return Ok(number);
            }
            let values = file.values(name, &[1])?;
            self.ignore(name);
            return Ok(values[0]);
        }
        let values = self.tensor_as(name, &self.number_shape(name), DType::F32)?;
        Ok(values.to_vec::<f32>()?[0])
    }

    /// The shape of a single number, which files have with or without a dimension.
    fn number_shape(&self, name: &str) -> Vec<usize> {
        let Files::Safetensors(files) = &self.files else {
            return Vec::new();
        };
        let info = files.get(&self.place(name));
        let shape = info.map(|info| info.shape.clone()).unwrap_or_default();
        if shape == [1] { shape } else { Vec::new() }
    }

    /// A weight of one-byte integers.
    pub fn bytes(&self, name: &str, shape: &[usize]) -> Result<Vec<u8>> {
        self.all_bytes(&[name.to_owned()], shape)
    }

    /// The same for several weights of the same shape, one after the other.
    pub fn all_bytes(&self, names: &[String], shape: &[usize]) -> Result<Vec<u8>> {
        let weights: Vec<_> = names
            .iter()
            .map(|name| (name.clone(), shape.to_vec()))
            .collect();
        match self.read(&weights)? {
            (bytes, Dtype::U8) => Ok(bytes),
            (_, dtype) => Err(unsupported(&names[0], dtype)),
        }
    }

    /// A weight of 8-bit floats, as it is stored
    pub fn codes(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        match self.read(&[(name.to_owned(), shape.to_vec())])? {
            (bytes, Dtype::F8_E4M3) => Ok(Tensor::from_bytes(
                &bytes,
                DType::F8E4M3,
                shape,
                self.device(),
            )?),
            (_, dtype) => Err(unsupported(name, dtype)),
        }
    }

    /// A table with a row for each token, in `{name}.weight`. It can also be the layer that
    /// gives the scores of the tokens. Files that are not GGUF have some more rows, which are
    /// left out.
    pub fn embedding(
        &self,
        name: &str,
        shape: [usize; 2],
        unused_rows: usize,
    ) -> Result<(Embedding, Linear)> {
        if !self.is_gguf() {
            let [rows, columns] = shape;
            let table = self.tensor(&format!("{name}.weight"), &[rows + unused_rows, columns])?;
            let table = table.slice(0, 0..rows)?;
            return Ok((Embedding::new(table.clone()), Linear::new(table, None)));
        }
        if let Files::Gguf(file) = &self.files {
            file.keep_rows(&format!("{name}.weight"), shape[0]);
        }
        let table = self.matrix(&[(name.to_owned(), shape[0])], &[], shape[1], None)?;
        let embedding = match &table {
            Weight::Dense(table) => Embedding::new(table.clone()),
            Weight::Quantized(table) => Embedding::quantized(*table.clone(), self.dtype),
        };
        Ok((embedding, Linear::new(table, None)))
    }

    /// How many rows `{name}.weight` has, if it is in a GGUF file
    pub fn rows_of_gguf(&self, name: &str) -> Option<usize> {
        match &self.files {
            Files::Gguf(file) => file.rows(&format!("{name}.weight")),
            Files::Safetensors(_) => None,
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
            let values = Tensor::from_bytes(&bytes, stored, shape, self.device())?;
            return Ok(values.cast(self.dtype)?.into());
        }
        if (self.compact, dtype) != (Some(Compact::Row), Dtype::F8_E4M3) {
            return Err(unsupported(place, dtype));
        }
        let codes = Tensor::from_bytes(&bytes, DType::F8E4M3, shape, self.device())?;
        let (name, shape) = (format!("{name}.weight_scale"), [count, rows, 1]);
        let (bytes, dtype) = self.read(&[(name.clone(), shape.to_vec())])?;
        let stored = float(dtype).ok_or_else(|| unsupported(&name, dtype))?;
        let scales = Tensor::from_bytes(&bytes, stored, shape, self.device())?;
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

    /// Whether all layers can be [joined](Self::joined). In some FP8 files, small ones have
    /// plain values.
    pub fn can_join(&self, parts: &[(String, usize)]) -> bool {
        let Files::Safetensors(files) = &self.files else {
            return true;
        };
        let dtype = |(name, _): &(String, usize)| {
            let info = files.get(&self.place(&format!("{name}.weight")));
            info.map(|info| info.dtype)
        };
        parts.windows(2).all(|two| dtype(&two[0]) == dtype(&two[1]))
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
        let weight = match self.signs(parts, r#in)? {
            Some(weight) if !bias => return Ok(Linear::new(weight, None).with_rounded_inputs()),
            Some(_) => return Err(Error::Config("a bias is not supported here".into())),
            None => self.matrix(parts, &[], r#in, None)?,
        };
        if !bias {
            return Ok(Linear::new(weight, None));
        }
        let shapes = parts
            .iter()
            .map(|(name, out)| (format!("{name}.bias"), vec![*out]));
        let shapes: Vec<_> = shapes.collect();
        let out = parts.iter().map(|(_, out)| out).sum::<usize>();
        let bias = self.values(&shapes, &[out], self.dtype)?;
        Ok(Linear::new(weight, Some(bias)))
    }

    /// Weights of -1, 0 and 1, if these are stored in that way. They take 4 bits, with a scale
    /// for each row.
    fn signs(&self, parts: &[(String, usize)], r#in: usize) -> Result<Option<Quantized>> {
        let Some(Compact::Signs { multiplies }) = self.compact else {
            return Ok(None);
        };
        let shapes = parts
            .iter()
            .map(|(name, out)| (format!("{name}.weight"), vec![out / 4, r#in]));
        let shapes: Vec<_> = shapes.collect();
        let is_small = |(name, _): &(String, _)| match &self.files {
            Files::Safetensors(files) => {
                files.get(&self.place(name)).map(|info| info.dtype) == Some(Dtype::U8)
            }
            Files::Gguf(_) => false,
        };
        if !shapes.iter().all(is_small) {
            return Ok(None);
        }
        if parts.iter().any(|(_, out)| out % 4 != 0) || !r#in.is_multiple_of(2) {
            let message = "layers with weights of -1, 0 and 1 have an unusual size";
            return Err(Error::Config(message.into()));
        }
        let (bytes, _) = self.read(&shapes)?;
        let rows = parts.iter().map(|(_, out)| out).sum::<usize>();
        let (mut codes, mut scales) = (Vec::with_capacity(rows * r#in / 2), Vec::new());
        let mut rest = &bytes[..];
        for (name, out) in parts {
            let part;
            (part, rest) = rest.split_at(out / 4 * r#in);
            // The first two bits of all bytes are the first quarter of the rows.
            for shift in [0, 2, 4, 6] {
                let code = |byte: u8| ((byte >> shift) & 3).wrapping_sub(1) & 15;
                codes.extend(
                    part.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|two| code(two[0]) | code(two[1]) << 4),
                );
            }
            let scale = self.number(&format!("{name}.weight_scale"))?;
            let scale = if multiplies { scale } else { scale.recip() };
            scales.extend(std::iter::repeat_n(scale, *out));
        }
        let codes = Tensor::from_bytes(&codes, DType::U8, [rows, r#in / 2], self.device())?;
        let scales = Tensor::from_slice(&scales, [rows, 1], self.device())?;
        let weight = Quantized::new(Format::I4, codes, scales, [1, r#in])?;
        Ok(Some(weight.prepare()?))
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
        if let Files::Gguf(file) = &self.files
            && order.is_none()
        {
            return match file.quantized(&shapes, &shape, self.device())? {
                Some(weight) => {
                    shapes.iter().for_each(|(name, _)| self.ignore(name));
                    Ok(weight.into())
                }
                None => Ok(self.values(&shapes, &shape, self.dtype)?.into()),
            };
        }
        let (mut bytes, dtype) = self.read(&shapes)?;
        if let Some(order) = order {
            bytes = reorder(&bytes, rows.iter().sum(), order.iter().cloned());
        }
        if let Some(stored) = float(dtype) {
            let values = Tensor::from_bytes(&bytes, stored, shape.clone(), self.device())?;
            let Some(factors) = self.row_factors(parts) else {
                return Ok(values.cast(self.dtype)?.into());
            };
            let rows = Tensor::from_slice(&factors, [factors.len(), 1], self.device())?;
            let values = values.reshape([factors.len(), r#in])?.cast(DType::F32)?;
            let values = mul(&values, &rows)?.cast(self.dtype)?;
            return Ok(values.reshape(shape)?.into());
        }
        let (Some(compact), Dtype::F8_E4M3) = (self.compact, dtype) else {
            return Err(unsupported(&shapes[0].0, dtype));
        };
        let block = match compact {
            Compact::Block(block) => block,
            Compact::Row | Compact::Matrix => [1, r#in],
            Compact::Signs { .. } => return Err(unsupported(&shapes[0].0, dtype)),
        };
        if block.contains(&0) {
            return Err(Error::Config("`weight_block_size` cannot be 0".into()));
        }
        let codes = Tensor::from_bytes(&bytes, DType::F8E4M3, shape, self.device())?;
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
            let shape = match compact {
                Compact::Block(_) | Compact::Row => vec![*rows, columns],
                Compact::Matrix | Compact::Signs { .. } => self.number_shape(&name),
            };
            (name, shape)
        });
        let shapes: Vec<_> = shapes.collect();
        let (mut bytes, mut dtype) = self.read(&shapes)?;
        if matches!(dtype, Dtype::F8_E8M0 | Dtype::U8) {
            // Only an exponent: 127 stands for 1, and each step doubles it. Some files call it a
            // whole number.
            let scale = |&byte: &u8| (f32::from(byte) - 127.0).exp2().to_le_bytes();
            bytes = bytes.iter().flat_map(scale).collect();
            dtype = Dtype::F32;
        }
        let stored = float(dtype).ok_or_else(|| unsupported(&shapes[0].0, dtype))?;
        if compact == Compact::Matrix {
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
        let scales = Tensor::from_bytes(&bytes, stored, blocks, self.device())?;
        Ok(Quantized::new(Format::F8E4M3, codes, scales, block)?
            .prepare()?
            .into())
    }

    /// For layers where each result is multiplied with a learned factor: `{name}.weight` gets
    /// them when it is read.
    pub fn multiply_rows(&self, name: &str, factors: Vec<f32>) {
        self.factors.borrow_mut().insert(name.into(), factors);
    }

    /// The factors of all rows, if there are any
    fn row_factors(&self, parts: &[(String, usize)]) -> Option<Vec<f32>> {
        let factors = self.factors.borrow();
        if !parts.iter().any(|(name, _)| factors.contains_key(name)) {
            return None;
        }
        let of_part = |(name, out): &(String, usize)| {
            let factors = factors.get(name).cloned();
            factors.unwrap_or_else(|| vec![1.0; *out])
        };
        Some(parts.iter().flat_map(of_part).collect())
    }

    /// For `nn::causal_conv1d`, which needs `[window, channels]`. The files have the
    /// positions of each channel next to each other. Each part has a number of channels.
    pub fn convolution(&self, parts: &[(String, usize)], window: usize) -> Result<Tensor> {
        let channels = parts.iter().map(|(_, channels)| channels).sum();
        // Some files leave out the dimension in the middle.
        let is_flat = |name: &str| match &self.files {
            Files::Safetensors(files) => {
                let info = files.get(&self.place(name));
                info.is_some_and(|info| info.shape.len() == 2)
            }
            Files::Gguf(_) => false,
        };
        let whole = |(name, channels): &(String, usize)| {
            let name = format!("{name}.weight");
            let shape = match is_flat(&name) {
                true => vec![*channels, window],
                false => vec![*channels, 1, window],
            };
            (name, shape)
        };
        let shapes: Vec<_> = parts.iter().map(whole).collect();
        let weight = self.values(&shapes, &[channels, window], self.dtype)?;
        let weight = weight.transpose(0, 1)?;
        let packed = Tensor::zeros([window, channels], self.dtype, self.device())?;
        packed.copy_from(&weight)?;
        Ok(packed)
    }

    /// `size` values in `{name}.weight`.
    pub fn rms_norm(&self, name: &str, size: usize, norm: Norm) -> Result<RmsNorm> {
        if norm.unit {
            // The length is the root of the sum, and not of the mean.
            let weight = vec![(size as f32).sqrt().recip(); size];
            let weight = Tensor::from_slice(&weight, [size], self.device())?;
            return Ok(RmsNorm::new(weight, norm.eps / size as f32));
        }
        if norm.is_plain {
            let weight = Tensor::from_slice(&vec![1.0; size], [size], self.device())?;
            return Ok(RmsNorm::new(weight.cast(self.dtype)?, norm.eps));
        }
        let name = format!("{name}.weight");
        // GGUF files have the sum.
        let weight = if norm.offset != 0.0 && !self.is_gguf() {
            // `BF16` has too few digits for the sum.
            affine(
                &self.tensor_as(&name, &[size], DType::F32)?,
                1.0,
                norm.offset,
            )?
        } else {
            self.tensor(&name, &[size])?
        };
        Ok(RmsNorm::new(weight, norm.eps))
    }

    /// The same for any kind of norm.
    pub fn norm(&self, name: &str, size: usize, norm: Norm) -> Result<AnyNorm> {
        if norm.groups > 1 {
            return Ok(AnyNorm::Groups(GroupNorm {
                weight: affine(
                    &self.tensor_as(&format!("{name}.weight"), &[size], DType::F32)?,
                    1.0,
                    norm.offset,
                )?,
                groups: norm.groups,
                eps: norm.eps,
            }));
        }
        if let Some(factor) = norm.gate {
            /// Values between the two small layers
            const SMALL: usize = 16;
            let gates = |part, out, r#in| {
                self.linear(&format!("{name}.gate_{part}_projection"), out, r#in, false)
            };
            return Ok(AnyNorm::Gated(Box::new(GatedNorm {
                norm: self.rms_norm(name, size, norm)?,
                gates: [gates("up", SMALL, size)?, gates("down", size, SMALL)?],
                factor,
            })));
        }
        if !norm.centered {
            return Ok(AnyNorm::Rms(self.rms_norm(name, size, norm)?));
        }
        let part = |part| self.tensor(&format!("{name}.{part}"), &[size]);
        let has_bias = self.has(&format!("{name}.bias"));
        let bias = has_bias.then(|| part("bias")).transpose()?;
        Ok(AnyNorm::Layer(LayerNorm::new(
            part("weight")?,
            bias,
            norm.eps,
        )))
    }

    /// The same as [`linear`](Self::linear), after each column was made one long.
    pub fn even_columns(&self, name: &str, out: usize, r#in: usize) -> Result<Linear> {
        let weight = self.tensor_as(&format!("{name}.weight"), &[out, r#in], DType::F32)?;
        let columns = rms_norm(&weight.transpose(0, 1)?, None, 0.0)?;
        let scale = (out as f32).sqrt().recip();
        let weight = affine(&columns.transpose(0, 1)?, scale, 0.0)?;
        Ok(Linear::new(weight.cast(self.dtype)?, None))
    }

    /// How fast each head of a layer with states forgets, or each value of its state, below
    /// 0. Most files have the logarithm.
    pub fn forget_scale(&self, name: &str, shape: &[usize]) -> Result<Tensor> {
        // Small changes add up from step to step.
        let scale = self.tensor_as(name, shape, DType::F32)?;
        if self.is_gguf() {
            return Ok(scale);
        }
        Ok(affine(&exp(&scale)?, -1.0, 0.0)?)
    }

    /// For queries or keys that turn with their position. Some GGUF files have the values
    /// of each head in another order.
    pub fn turn_heads(&self, name: &str, heads: usize, size: usize) {
        if let Files::Gguf(file) = &self.files {
            file.turn_heads(&format!("{name}.weight"), heads, size);
            file.turn_heads(&format!("{name}.bias"), heads, size);
        }
    }

    /// Where a GGUF file has each group of rows, if it is not the usual place.
    pub fn order_rows(&self, name: &str, ranges: &[Range<usize>]) {
        if let Files::Gguf(file) = &self.files {
            file.order_rows(name, ranges);
        }
    }

    /// The same for columns.
    pub fn order_columns(&self, name: &str, ranges: &[Range<usize>]) {
        if let Files::Gguf(file) = &self.files {
            file.order_columns(name, ranges);
        }
    }

    /// For weights that may be in the file, but have no effect.
    pub fn ignore(&self, name: &str) {
        self.unused.borrow_mut().remove(&self.place(name));
    }

    /// The same for `{name}.weight`.
    pub fn ignore_weight(&self, name: &str) {
        self.ignore(&format!("{name}.weight"));
    }

    /// For parts of a larger model that have nothing to do with the next token.
    pub fn ignore_parts(&self, starts: &[&str]) {
        let is_ignored = |name: &String| starts.iter().any(|start| name.starts_with(start));
        self.unused.borrow_mut().retain(|name| !is_ignored(name));
    }

    /// The same for weights of every layer, by the last part of their names.
    pub fn ignore_ends(&self, end: &str) {
        self.unused.borrow_mut().retain(|name| !name.ends_with(end));
    }

    /// Fails if there is a weight that nothing has asked for.
    pub fn finish(self) -> Result<()> {
        self.finish_parts(&[""])
    }

    /// The same for all weights with names that start like this.
    pub fn finish_parts(&self, starts: &[&str]) -> Result<()> {
        let unused = self.unused.borrow();
        let is_meant = |name: &&String| starts.iter().any(|start| name.starts_with(start));
        let mut unused = unused.iter().filter(is_meant);
        let Some(first) = unused.next() else {
            return Ok(());
        };
        let count = 1 + unused.count();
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
