//! How Gemma 4 12B reads pictures. There is no encoder: each large patch becomes one vector, and
//! all layers for text work on them.

use nn::{DType, LayerNorm, Linear, Tensor, add, affine, embedding, rms_norm};

use crate::{
    Error, Result,
    decoder::Vision,
    image::{Cut, Filter, Fit, MarkNames, Patches},
    models::{Opened, PictureSettings, Pictures},
    weights::{PictureNames, Weights},
};

pub(super) const PICTURES: Pictures = Pictures {
    marks: MarkNames {
        text: None,
        group: "<|image|>",
        start: Some("<|image>"),
        line: None,
        end: Some("<image|>"),
    },
    starts: &["model.vision_embedder.", "model.embed_vision."],
    gguf: PictureNames {
        layers: "",
        parts: &[],
        outside: &[
            ("v.patch_norm.1", "model.vision_embedder.patch_ln1"),
            ("v.patch_embd", "model.vision_embedder.patch_dense"),
            ("v.patch_norm.2", "model.vision_embedder.patch_ln2"),
            (
                "v.position_embd.weight",
                "model.vision_embedder.pos_embedding",
            ),
            ("v.patch_norm.3", "model.vision_embedder.pos_norm"),
            (
                "mm.input_projection",
                "model.embed_vision.embedding_projection",
            ),
        ],
        is_turned: false,
    },
    open: |settings, weights| Embedder::open(settings, weights),
};

const NORM_EPS: f32 = 1e-5;

struct Embedder {
    input_norm: LayerNorm,
    input: Linear,
    norm: LayerNorm,
    /// Learned vectors for each column and for each row: `[places, hidden]`
    places: [Tensor; 2],
    places_norm: LayerNorm,
    eps: f32,
    output: Linear,
    dtype: DType,
}

impl Embedder {
    fn open(mut settings: PictureSettings, weights: &Weights) -> Result<Opened> {
        let vision = &mut settings.vision;
        let hidden = vision.size("mm_embed_dim")?;
        let count = vision.size("mm_posemb_size")?;
        let eps = vision.required("rms_norm_eps")?;
        vision.only("output_proj_dims", hidden)?;
        // Several small patches are one large one. Older files also have its size.
        let patch = settings.number("patch_size")? * settings.number("pooling_kernel_size")?;
        settings.vision.only("model_patch_size", patch)?;
        let cut = Cut {
            patch,
            group: 1,
            fit: Fit::Groups(settings.number("max_soft_tokens")?),
            filter: Filter::Cubic,
            is_spatial: false,
            sees_ahead: true,
        };

        let name = |part: &str| format!("model.vision_embedder.{part}");
        let values = 3 * patch * patch;
        let by_color = |part: &str, rows: usize| {
            let weight = weights.tensor_as(&name(part), &shape(rows, values), DType::F32)?;
            if weights.is_gguf() {
                return Ok(weight);
            }
            // The other files have the three colors of each pixel next to each other.
            let weight = weight.reshape([rows, patch * patch, 3])?;
            let turned = Tensor::zeros([rows, 3, patch * patch], DType::F32, weights.device())?;
            turned.copy_from(&weight.transpose(1, 2)?)?;
            Ok::<_, Error>(turned.reshape(shape(rows, values))?)
        };
        let read = |part: &str| weights.tensor_as(&name(part), &[hidden], DType::F32);
        let norm = |part: &str| -> Result<_> {
            let bias = read(&format!("{part}.bias"))?;
            let weight = read(&format!("{part}.weight"))?;
            Ok(LayerNorm::new(weight, Some(bias), NORM_EPS))
        };
        // The two directions are in another order, too.
        let is_gguf = weights.is_gguf();
        let all = if is_gguf {
            [2, count, hidden]
        } else {
            [count, 2, hidden]
        };
        let all = weights.tensor_as(&name("pos_embedding"), &all, DType::F32)?;
        let places = |direction: usize| -> Result<_> {
            let part = all.slice(usize::from(!is_gguf), direction..direction + 1)?;
            Ok(part.reshape([count, hidden])?)
        };
        let project = "model.embed_vision.embedding_projection";
        let embedder = Self {
            input_norm: LayerNorm::new(
                by_color("patch_ln1.weight", 1)?,
                Some(by_color("patch_ln1.bias", 1)?),
                NORM_EPS,
            ),
            input: Linear::new(
                by_color("patch_dense.weight", hidden)?,
                Some(read("patch_dense.bias")?),
            ),
            norm: norm("patch_ln2")?,
            places: [places(0)?, places(1)?],
            places_norm: norm("pos_norm")?,
            eps,
            output: weights.linear(project, settings.hidden, hidden, false)?,
            dtype: weights.dtype(),
        };
        Ok((cut, Box::new(embedder)))
    }
}

/// One row is a list.
fn shape(rows: usize, values: usize) -> Vec<usize> {
    if rows == 1 {
        vec![values]
    } else {
        vec![rows, values]
    }
}

impl Vision for Embedder {
    fn forward(&self, patches: &Patches) -> nn::Result<Tensor> {
        let device = self.places[0].device();
        let count = patches.count();
        let shape = [count, patches.pixels.len() / count.max(1)];
        let x = Tensor::from_bytes(&patches.pixels, DType::U8, shape, device)?;
        let x = affine(&x.cast(DType::F32)?, 1.0 / 255.0, 0.0)?;
        let x = self.input.forward(&self.input_norm.forward(&x)?)?;
        let mut x = self.norm.forward(&x)?;
        // The columns come first.
        for (direction, places) in [1, 0].into_iter().zip(&self.places) {
            let at: Vec<_> = patches.places().map(|at| at[direction] as i32).collect();
            let at = Tensor::from_slice(&at, [count], device)?;
            x = add(&x, &embedding(&at, places)?)?;
        }
        let x = rms_norm(&self.places_norm.forward(&x)?, None, self.eps)?;
        self.output.forward(&x.cast(self.dtype)?)
    }
}
