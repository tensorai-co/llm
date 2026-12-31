//! How Gemma 4 E2B and E4B read pictures.

use nn::{
    AttentionOptions, DType, Linear, RmsNorm, Tensor, add, affine, attention, cat, clamp,
    embedding, gelu_tanh, mean, mul, rms_norm, rope, rope_frequencies,
};

use crate::{
    Error, Result,
    config::Norm,
    decoder::Vision,
    image::{Cut, Fit, MarkNames, Patches},
    layers::PatchInput,
    models::{Opened, PictureSettings, Pictures},
    weights::{PictureNames, Weights},
};

pub(super) const PICTURES: Pictures = Pictures {
    marks: MarkNames {
        group: "<|image|>",
        start: Some("<|image>"),
        line: None,
        end: Some("<image|>"),
    },
    starts: &["model.vision_tower.", "model.embed_vision."],
    gguf: PictureNames {
        layers: "model.vision_tower.encoder.layers",
        parts: &[
            ("attn_q", "self_attn.q_proj"),
            ("attn_k", "self_attn.k_proj"),
            ("attn_v", "self_attn.v_proj"),
            ("attn_out", "self_attn.o_proj"),
            ("attn_q_norm", "self_attn.q_norm"),
            ("attn_k_norm", "self_attn.k_norm"),
            ("ffn_gate", "mlp.gate_proj"),
            ("ffn_up", "mlp.up_proj"),
            ("ffn_down", "mlp.down_proj"),
            ("ln1", "input_layernorm"),
            ("attn_post_norm", "post_attention_layernorm"),
            ("ln2", "pre_feedforward_layernorm"),
            ("ffn_post_norm", "post_feedforward_layernorm"),
        ],
        outside: &[
            ("v.patch_embd", INPUT),
            ("v.position_embd.weight", PLACES),
            (
                "mm.input_projection",
                "model.embed_vision.embedding_projection",
            ),
        ],
        is_turned: false,
    },
    open: |settings, weights| Encoder::open(settings, weights),
};

const INPUT: &str = "model.vision_tower.patch_embedder.input_proj";
const PLACES: &str = "model.vision_tower.patch_embedder.position_embedding_table";

/// A layer that keeps what goes in and what comes out in a range.
struct Clipped {
    layer: Linear,
    input: [f32; 2],
    output: [f32; 2],
}

impl Clipped {
    fn open(weights: &Weights, name: &str, out: usize, r#in: usize) -> Result<Self> {
        let range = |part: &str| -> Result<[f32; 2]> {
            Ok([
                weights.number(&format!("{name}.{part}_min"))?,
                weights.number(&format!("{name}.{part}_max"))?,
            ])
        };
        let (input, output) = (range("input")?, range("output")?);
        // GGUF files leave out this part of the name.
        let inside = if weights.is_gguf() { "" } else { ".linear" };
        Ok(Self {
            layer: weights.linear(&format!("{name}{inside}"), out, r#in, false)?,
            input,
            output,
        })
    }

    fn forward(&self, x: &Tensor) -> nn::Result<Tensor> {
        let x = clamp(x, self.input[0], self.input[1])?;
        clamp(&self.layer.forward(&x)?, self.output[0], self.output[1])
    }
}

struct EncoderLayer {
    /// Queries, keys and values
    input: [Clipped; 3],
    /// For queries and keys
    head_norms: [RmsNorm; 2],
    output: Clipped,
    /// Before and after attention, before and after the other part
    norms: [RmsNorm; 4],
    gate: Clipped,
    up: Clipped,
    down: Clipped,
}

struct Encoder {
    input: PatchInput,
    /// Learned vectors for each column and for each row: `[places, hidden]`
    places: [Tensor; 2],
    /// For one half of a head
    frequencies: Tensor,
    heads: usize,
    layers: Vec<EncoderLayer>,
    eps: f32,
    output: Linear,
    dtype: DType,
}

impl Encoder {
    fn open(mut settings: PictureSettings, weights: &Weights) -> Result<Opened> {
        let vision = &mut settings.vision;
        let (hidden, heads) = (
            vision.size("hidden_size")?,
            vision.size("num_attention_heads")?,
        );
        let inner = vision.size("intermediate_size")?;
        let layers = vision.size("num_hidden_layers")?;
        let patch = vision.size("patch_size")?;
        let group = vision.size("pooling_kernel_size")?;
        let count = vision.size("position_embedding_size")?;
        let eps = vision.required("rms_norm_eps")?;
        let base = settings.rope_base(100.0)?;
        let vision = &mut settings.vision;
        vision.only("num_key_value_heads", heads)?;
        vision.only("hidden_activation", "gelu_pytorch_tanh")?;
        vision.only("standardize", false)?;
        vision.only("use_clipped_linears", true)?;
        vision.only("attention_bias", false)?;
        let head = hidden / heads;
        vision.only("head_dim", head)?;
        if hidden % heads != 0 || head % 4 != 0 {
            let message = "the sizes in `vision_config` do not fit together";
            return Err(Error::Config(message.into()));
        }
        let cut = Cut {
            patch,
            group,
            fit: Fit::Groups(settings.number("max_soft_tokens")?),
            is_spatial: false,
        };

        let layer = |index: usize| {
            let name = |part: &str| format!("model.vision_tower.encoder.layers.{index}.{part}");
            let norm = |part, size| weights.rms_norm(&name(part), size, Norm::rms(eps));
            let clipped = |part: &str, out, r#in| Clipped::open(weights, &name(part), out, r#in);
            let input = |part: &str| clipped(&format!("self_attn.{part}_proj"), hidden, hidden);
            Ok(EncoderLayer {
                input: [input("q")?, input("k")?, input("v")?],
                head_norms: [
                    norm("self_attn.q_norm", head)?,
                    norm("self_attn.k_norm", head)?,
                ],
                output: input("o")?,
                norms: [
                    norm("input_layernorm", hidden)?,
                    norm("post_attention_layernorm", hidden)?,
                    norm("pre_feedforward_layernorm", hidden)?,
                    norm("post_feedforward_layernorm", hidden)?,
                ],
                gate: clipped("mlp.gate_proj", inner, hidden)?,
                up: clipped("mlp.up_proj", inner, hidden)?,
                down: clipped("mlp.down_proj", hidden, inner)?,
            })
        };
        let places = weights.tensor_as(PLACES, &[2, count, hidden], DType::F32)?;
        let places = |direction: usize| -> Result<_> {
            let part = places.slice(0, direction..direction + 1)?;
            Ok(part.reshape([count, hidden])?)
        };
        let project = "model.embed_vision.embedding_projection";
        // From -1 to 1
        let colors = [[0.5; 3]; 2];
        let encoder = Self {
            input: PatchInput::new(colors, patch_weight(weights, hidden, patch)?, None)?,
            places: [places(0)?, places(1)?],
            frequencies: rope_frequencies(head / 2, base, weights.device())?,
            heads,
            layers: (0..layers).map(layer).collect::<Result<_>>()?,
            eps,
            output: weights.linear(project, settings.hidden, hidden, false)?,
            dtype: weights.dtype(),
        };
        Ok((cut, Box::new(encoder)))
    }
}

/// `[hidden, values]`, where the values of a patch are first all red ones, then green and blue.
fn patch_weight(weights: &Weights, hidden: usize, patch: usize) -> Result<Tensor> {
    let name = format!("{INPUT}.weight");
    let shape = [hidden, 3 * patch * patch];
    if weights.is_gguf() {
        let weight = weights.tensor_as(&name, &[hidden, 3, patch, patch], DType::F32)?;
        return Ok(weight.reshape(shape)?);
    }
    // The other files have the three colors of each pixel next to each other.
    let weight = weights.tensor_as(&name, &shape, DType::F32)?;
    let weight = weight.reshape([hidden, patch * patch, 3])?;
    let turned = Tensor::zeros([hidden, 3, patch * patch], DType::F32, weights.device())?;
    turned.copy_from(&weight.transpose(1, 2)?)?;
    Ok(turned.reshape(shape)?)
}

/// Where each patch is
struct Position {
    columns: Tensor,
    rows: Tensor,
}

impl Encoder {
    /// Turns the first half of each head with the columns, and the second half with the rows.
    fn turn(&self, x: &Tensor, at: &Position) -> nn::Result<Tensor> {
        let half = x.shape()[3] / 2;
        let first = rope(&x.slice(3, 0..half)?, &at.columns, &self.frequencies)?;
        let second = rope(&x.slice(3, half..2 * half)?, &at.rows, &self.frequencies)?;
        cat(&[&first, &second], 3)
    }

    fn attend(&self, layer: &EncoderLayer, x: &Tensor, at: &Position) -> nn::Result<Tensor> {
        let (length, hidden) = (x.shape()[0], x.shape()[1]);
        let heads = |part: &Clipped| {
            let x = part.forward(x)?;
            x.reshape([1, length, self.heads, hidden / self.heads])?
                .transpose(1, 2)
        };
        let [q, k, v] = &layer.input;
        let [q_norm, k_norm] = &layer.head_norms;
        let q = self.turn(&q_norm.forward(&heads(q)?)?, at)?;
        let k = self.turn(&k_norm.forward(&heads(k)?)?, at)?;
        let v = rms_norm(&heads(v)?, None, self.eps)?;
        let y = attention(&q, &k, &v, &AttentionOptions::new().scale(1.0))?;
        layer
            .output
            .forward(&y.transpose(1, 2)?.reshape([length, hidden])?)
    }
}

impl Vision for Encoder {
    fn forward(&self, patches: &Patches) -> nn::Result<Tensor> {
        let device = self.frequencies.device();
        let along = |direction: usize| {
            let all: Vec<_> = patches.places().map(|at| at[direction] as i32).collect();
            Tensor::from_slice(&all, [all.len()], device)
        };
        let at = Position {
            columns: along(1)?,
            rows: along(0)?,
        };
        let x = self.input.forward(patches)?;
        let x = add(&x, &embedding(&at.columns, &self.places[0])?)?;
        let x = add(&x, &embedding(&at.rows, &self.places[1])?)?;
        let mut x = x.cast(self.dtype)?;
        for layer in &self.layers {
            let [before, after, before_mlp, after_mlp] = &layer.norms;
            let y = self.attend(layer, &before.forward(&x)?, &at)?;
            x = add(&x, &after.forward(&y)?)?;
            let y = before_mlp.forward(&x)?;
            let gate = gelu_tanh(&layer.gate.forward(&y)?)?;
            let y = layer.down.forward(&mul(&gate, &layer.up.forward(&y)?)?)?;
            x = add(&x, &after_mlp.forward(&y)?)?;
        }
        // The mean of each group, in more digits
        let (hidden, group) = (x.shape()[1], patches.group * patches.group);
        let groups = patches.count() / group;
        let x = x.cast(DType::F32)?.reshape([groups, group, hidden])?;
        let x = mean(&x, 1)?.reshape([groups, hidden])?;
        let x = affine(&x, (hidden as f32).sqrt(), 0.0)?;
        let x = rms_norm(&x, None, self.eps)?.cast(self.dtype)?;
        self.output.forward(&x)
    }
}
