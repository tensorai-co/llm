//! Weights from a GGUF file, under the names that they have in the original model.

use std::{
    cell::RefCell,
    collections::{BTreeSet, HashMap},
    ops::Range,
    path::Path,
};

use gguf::{Checkpoint, Conformance, Dtype, ReadOptions, TensorInfo};
use nn::{Device, Quantized};

use super::blocks::{self, Rows};
use crate::{Error, Result};

/// What is special about the GGUF files of a kind of model.
#[derive(Debug)]
pub(crate) struct Names {
    /// What the files call this kind of model
    pub arch: &'static [&'static str],
    /// Parts of a layer in the file and here, where they differ from [`PARTS`]. Single numbers
    /// are in the header, in a list with one for each layer.
    pub parts: &'static [(&'static str, &'static str)],
    /// Whether the rows of queries and keys are in the order of an older kind of `rope`
    pub is_turned: bool,
}

/// The same for the second file, which has the part that reads pictures.
#[derive(Debug)]
pub(crate) struct PictureNames {
    /// What the names of a layer start with here, before its number
    pub layers: &'static str,
    /// Parts of a layer in the file and here
    pub parts: &'static [(&'static str, &'static str)],
    /// Weights outside of the layers
    pub outside: &'static [(&'static str, &'static str)],
    /// Whether the rows of queries and keys are in the order of an older kind of `rope`
    pub is_turned: bool,
}

/// Weights outside of the layers, in the file and here. `{}` is as in [`PARTS`].
const OUTSIDE: &[(&str, &str)] = &[
    ("token_embd", "model.embed_tokens"),
    ("token_embd_norm", "model.norm"),
    ("output", "lm_head"),
    ("output_norm", "model.norm"),
    ("altup_proj", "model.altup_projections.{}"),
    ("altup_unembd_proj", "model.altup_unembed_projections.{}"),
    ("per_layer_token_embd", "model.embed_tokens_per_layer"),
    ("per_layer_model_proj", "model.per_layer_model_projection"),
    ("per_layer_proj_norm", "model.per_layer_projection_norm"),
];

/// Parts of a layer in the file and here, as in most models. `{}` is the number of an
/// expert. In the file, all experts are in one weight.
const PARTS: &[(&str, &str)] = &[
    ("attn_q", "self_attn.q_proj"),
    ("attn_k", "self_attn.k_proj"),
    ("attn_v", "self_attn.v_proj"),
    ("attn_output", "self_attn.o_proj"),
    ("attn_q_norm", "self_attn.q_norm"),
    ("attn_k_norm", "self_attn.k_norm"),
    ("attn_norm", "input_layernorm"),
    ("ffn_norm", "post_attention_layernorm"),
    ("ffn_gate", "mlp.gate_proj"),
    ("ffn_up", "mlp.up_proj"),
    ("ffn_down", "mlp.down_proj"),
    ("ffn_gate_inp", "mlp.gate"),
    ("ffn_gate_exps", "mlp.experts.{}.gate_proj"),
    ("ffn_up_exps", "mlp.experts.{}.up_proj"),
    ("ffn_down_exps", "mlp.experts.{}.down_proj"),
    ("exp_probs_b.bias", "mlp.gate.e_score_correction_bias"),
];

/// Where a weight is in the file: a number of rows, from the first one on
#[derive(Clone)]
struct Place {
    tensor: String,
    first: usize,
    rows: usize,
}

/// The order of the rows or columns in the file, for each part of the official weight
#[derive(Default)]
struct Order {
    rows: Option<Vec<usize>>,
    columns: Option<Vec<Range<usize>>>,
}

pub(super) struct File {
    files: Checkpoint,
    places: RefCell<HashMap<String, Place>>,
    numbers: HashMap<String, f32>,
    orders: RefCell<HashMap<String, Order>>,
    is_turned: bool,
}

impl File {
    pub fn open(path: &Path, names: &Names) -> Result<Self> {
        let options = ReadOptions::from(Conformance::Reference).skip_arrays_over(1024);
        let files = Checkpoint::open_with(path, options)?;
        let arch = files.metadata().arch().unwrap_or("nothing");
        if !names.arch.contains(&arch) {
            let wanted = names.arch.join(" or ");
            return Err(Error::Weight(format!(
                "the GGUF file is for `{arch}`, but config.json needs one for `{wanted}`"
            )));
        }
        // The last layers can be there only to guess several tokens at once.
        let count = |name| files.metadata().arch_count(name).unwrap_or(0) as usize;
        let layers = count("block_count").saturating_sub(count("nextn_predict_layers"));
        let mut numbers = HashMap::new();
        for (key, part) in names.parts {
            let all = files.metadata().f32s(key).unwrap_or_default();
            for (index, number) in all.iter().take(layers).enumerate() {
                numbers.insert(format!("model.layers.{index}.{part}"), *number);
            }
        }
        // These follow from the settings.
        let is_known =
            |tensor: &str| tensor.starts_with("rope_freqs.") || tensor.starts_with("rope_factors_");
        let places = places(&files, |tensor| {
            let name = || official(tensor, names, layers);
            (!is_known(tensor)).then(name).flatten()
        })?;
        Ok(Self {
            files,
            places: places.into(),
            numbers,
            orders: RefCell::default(),
            is_turned: names.is_turned,
        })
    }

    /// Opens the file with the part that reads pictures.
    pub fn open_pictures(path: &Path, names: &PictureNames) -> Result<Self> {
        let files = Checkpoint::open_with(path, ReadOptions::from(Conformance::Reference))?;
        let arch = files.metadata().arch().unwrap_or("nothing");
        if arch != "clip" {
            return Err(Error::Weight(format!(
                "the GGUF file for pictures is for `{arch}`"
            )));
        }
        let places = places(&files, |tensor| official_picture(tensor, names))?;
        Ok(Self {
            files,
            places: places.into(),
            numbers: HashMap::new(),
            orders: RefCell::default(),
            is_turned: names.is_turned,
        })
    }

    pub fn names(&self) -> BTreeSet<String> {
        self.places.borrow().keys().cloned().collect()
    }

    pub fn has(&self, name: &str) -> bool {
        self.places.borrow().contains_key(name)
    }

    /// How many rows a weight has.
    pub fn rows(&self, name: &str) -> Option<usize> {
        self.places.borrow().get(name).map(|place| place.rows)
    }

    /// Leaves out the rows after the first ones.
    pub fn keep_rows(&self, name: &str, rows: usize) {
        if let Some(place) = self.places.borrow_mut().get_mut(name) {
            place.rows = place.rows.min(rows);
        }
    }

    /// A number from the header.
    pub fn number(&self, name: &str) -> Option<f32> {
        self.numbers.get(name).copied()
    }

    /// The rows of queries or keys, if this file has them in the other order: there, the
    /// two halves of each head take turns.
    pub fn turn_heads(&self, name: &str, heads: usize, size: usize) {
        if !self.is_turned || heads == 0 {
            return;
        }
        let half = (size / 2).max(1);
        let place = |row: usize| row / size * size + row % size % half * 2 + row % size / half;
        let rows = (0..heads * size).map(place).collect();
        self.set(name, |order| order.rows = Some(rows));
    }

    /// The file has the rows of a weight in these ranges.
    pub fn order_rows(&self, name: &str, ranges: &[Range<usize>]) {
        let rows = ranges.iter().cloned().flatten().collect();
        self.set(name, |order| order.rows = Some(rows));
    }

    /// The same for columns.
    pub fn order_columns(&self, name: &str, ranges: &[Range<usize>]) {
        self.set(name, |order| order.columns = Some(ranges.to_vec()));
    }

    fn set(&self, name: &str, change: impl FnOnce(&mut Order)) {
        change(self.orders.borrow_mut().entry(name.to_owned()).or_default());
    }

    fn place(&self, name: &str) -> Result<(Place, &TensorInfo)> {
        let place = self.places.borrow().get(name).cloned();
        let info = place
            .as_ref()
            .and_then(|place| self.files.get(&place.tensor));
        let missing = || Error::Weight(format!("the weight `{name}` is missing"));
        place.zip(info).ok_or_else(missing)
    }

    pub fn dtype(&self, name: &str) -> Result<Dtype> {
        Ok(self.place(name)?.1.dtype)
    }

    /// The bytes that a weight needs on a device. Plain values get this type.
    pub fn bytes_of(&self, name: &str, dtype: nn::DType) -> usize {
        let Ok((place, info)) = self.place(name) else {
            return 0;
        };
        let columns = info.dimensions.first().copied().unwrap_or(1) as usize;
        if !blocks::is_known(info.dtype) {
            return place.rows * columns * dtype.size();
        }
        let (elements, bytes) = (info.dtype.block_elements(), info.dtype.block_bytes());
        place.rows * (columns as u64 / elements * bytes) as usize
    }

    /// The bytes of a weight, after checking its shape. The file leaves out some
    /// dimensions of 1, and adds others.
    fn read(&self, name: &str, shape: &[usize]) -> Result<Vec<u8>> {
        let (place, info) = self.place(name)?;
        let columns = info.dimensions.first().copied().unwrap_or(1);
        let values = place.rows as u64 * columns;
        let wanted = shape.iter().product::<usize>() as u64;
        let is_matrix = shape.iter().filter(|&&size| size > 1).count() > 1;
        let last = shape.last().copied().unwrap_or(1) as u64;
        if values != wanted || (is_matrix && columns != last) {
            let rows = place.rows;
            return Err(Error::Weight(format!(
                "the weight `{name}` has the shape [{rows}, {columns}], but config.json says \
                 {shape:?}"
            )));
        }
        let row = columns / info.dtype.block_elements() * info.dtype.block_bytes();
        let mut bytes = vec![0; place.rows * row as usize];
        let start = place.first as u64 * row;
        self.files
            .read_part_into(&place.tensor, start, &mut bytes)?;
        Ok(bytes)
    }

    /// The values of a weight as `F32`.
    pub fn values(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let bytes = self.read(name, shape)?;
        let (place, info) = self.place(name)?;
        let columns = info.dimensions.first().copied().unwrap_or(1) as usize;
        let orders = self.orders.borrow();
        let order = orders.get(name);
        let rows = order.and_then(|order| order.rows.as_deref());
        let ranges = order.and_then(|order| order.columns.as_deref());
        if blocks::is_known(info.dtype) {
            let part = Rows {
                dtype: info.dtype,
                bytes: &bytes,
                order: rows,
                columns: ranges,
            };
            return Ok(blocks::values(&part, columns));
        }
        let halves = || bytes.as_chunks::<2>().0.iter().copied();
        let values: Vec<f32> = match info.dtype {
            Dtype::F32 => {
                let words = bytes.as_chunks::<4>().0.iter().copied();
                words.map(f32::from_le_bytes).collect()
            }
            Dtype::F16 => halves()
                .map(|half| half::f16::from_le_bytes(half).to_f32())
                .collect(),
            Dtype::BF16 => halves()
                .map(|half| half::bf16::from_le_bytes(half).to_f32())
                .collect(),
            dtype => {
                return Err(Error::Weight(format!(
                    "the weight `{name}` has the type {dtype}, which is not supported here"
                )));
            }
        };
        if rows.is_none() && ranges.is_none() {
            return Ok(values);
        }
        // A list of single values has one in each row, whatever the file says.
        let columns = if rows.is_some_and(|rows| rows.len() == values.len()) {
            1
        } else {
            columns
        };
        let count = rows.map_or(place.rows, <[usize]>::len);
        let mut sorted = Vec::with_capacity(values.len());
        for row in 0..count {
            let row = rows.map_or(row, |rows| rows[row]);
            let row = &values[row * columns..(row + 1) * columns];
            match ranges {
                Some(ranges) => {
                    let parts = ranges.iter().flat_map(|range| &row[range.clone()]);
                    sorted.extend(parts);
                }
                None => sorted.extend(row),
            }
        }
        Ok(sorted)
    }

    /// Several matrices as one that stays small, or `None` if there are plain values.
    pub fn quantized(
        &self,
        weights: &[(String, Vec<usize>)],
        shape: &[usize],
        device: &Device,
    ) -> Result<Option<Quantized>> {
        for (name, _) in weights {
            if !blocks::is_known(self.dtype(name)?) {
                return Ok(None);
            }
        }
        let read = |(name, shape): &(String, Vec<usize>)| self.read(name, shape);
        let bytes: Vec<_> = weights.iter().map(read).collect::<Result<_>>()?;
        let orders = self.orders.borrow();
        let mut parts = Vec::with_capacity(weights.len());
        for ((name, _), bytes) in weights.iter().zip(&bytes) {
            let order = orders.get(name);
            parts.push(Rows {
                dtype: self.dtype(name)?,
                bytes,
                order: order.and_then(|order| order.rows.as_deref()),
                columns: order.and_then(|order| order.columns.as_deref()),
            });
        }
        blocks::quantized(&parts, shape, device).map(Some)
    }
}

/// Where each weight is in the files. `official` gives its name here, or `None` if it is not
/// used.
fn places(
    files: &Checkpoint,
    official: impl Fn(&str) -> Option<String>,
) -> Result<HashMap<String, Place>> {
    let mut places = HashMap::new();
    for (tensor, info) in files.tensors() {
        let Some(name) = official(tensor) else {
            continue;
        };
        let shape = info.row_major_shape()?;
        let (columns, above) = shape.split_last().unwrap_or((&1, &[]));
        let rows: usize = above.iter().product();
        let count = match name.contains("{}") {
            true => above.first().copied().unwrap_or(1),
            false => 1,
        };
        if *columns == 0 || count == 0 {
            return Err(Error::Weight(format!("the weight `{tensor}` is empty")));
        }
        for index in 0..count {
            let place = Place {
                tensor: tensor.to_owned(),
                first: rows / count * index,
                rows: rows / count,
            };
            places.insert(name.replace("{}", &index.to_string()), place);
        }
    }
    Ok(places)
}

/// The same as [`official`] for the file with the part that reads pictures. The one for sound
/// can be in the same file.
fn official_picture(tensor: &str, names: &PictureNames) -> Option<String> {
    if tensor.starts_with("a.") || tensor.starts_with("mm.a.") {
        return None;
    }
    let layer = tensor.strip_prefix("v.blk.").and_then(|rest| {
        let (index, part) = rest.split_once('.')?;
        let part = translate(&[names.parts], part)?;
        Some(format!("{}.{index}.{part}", names.layers))
    });
    let name = layer.or_else(|| translate(&[names.outside], tensor));
    Some(name.unwrap_or_else(|| tensor.to_owned()))
}

/// The official name of a weight, or `None` if it is in a layer that is not used. Unknown
/// names stay as they are, so that nobody asks for them, which is an error later.
fn official(tensor: &str, names: &Names, layers: usize) -> Option<String> {
    let layer = tensor.strip_prefix("blk.").and_then(|rest| {
        let (index, part) = rest.split_once('.')?;
        Some((index.parse::<usize>().ok()?, part))
    });
    let name = match layer {
        Some((index, _)) if index >= layers => return None,
        Some((index, part)) => translate(&[names.parts, PARTS], part)
            .map(|part| format!("model.layers.{index}.{part}")),
        None => translate(&[OUTSIDE], tensor),
    };
    Some(name.unwrap_or_else(|| tensor.to_owned()))
}

/// Looks for a name in several tables. Some entries are for a whole name, and others for one
/// without its ending.
fn translate(tables: &[&[(&str, &str)]], name: &str) -> Option<String> {
    let (start, ending) = name.rsplit_once('.').unwrap_or((name, ""));
    tables.iter().find_map(|table| {
        let whole = find(table, name).map(str::to_owned);
        whole.or_else(|| Some(format!("{}.{ending}", find(table, start)?)))
    })
}

fn find<'a>(table: &[(&str, &'a str)], name: &str) -> Option<&'a str> {
    let entry = table.iter().find(|(from, _)| *from == name);
    entry.map(|(_, to)| *to)
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAMES: Names = Names {
        arch: &["test"],
        parts: &[
            ("ssm_a", "mamba.A_log"),
            ("ffn_norm", "pre_ff_layernorm.weight"),
        ],
        is_turned: false,
    };

    #[test]
    fn finds_official_names() {
        let name = |tensor| official(tensor, &NAMES, 2);
        for (tensor, expected) in [
            ("token_embd.weight", "model.embed_tokens.weight"),
            ("output.weight", "lm_head.weight"),
            (
                "blk.1.attn_q.weight",
                "model.layers.1.self_attn.q_proj.weight",
            ),
            ("blk.1.attn_q.bias", "model.layers.1.self_attn.q_proj.bias"),
            ("blk.0.ssm_a", "model.layers.0.mamba.A_log"),
            ("blk.0.ffn_norm", "model.layers.0.pre_ff_layernorm.weight"),
            (
                "blk.0.ffn_up_exps.weight",
                "model.layers.0.mlp.experts.{}.up_proj.weight",
            ),
            (
                "blk.0.exp_probs_b.bias",
                "model.layers.0.mlp.gate.e_score_correction_bias",
            ),
            ("blk.0.new_part.weight", "blk.0.new_part.weight"),
        ] {
            assert_eq!(name(tensor).as_deref(), Some(expected), "{tensor}");
        }
        assert_eq!(name("blk.2.attn_q.weight"), None);
    }
}
