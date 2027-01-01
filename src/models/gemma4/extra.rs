use nn::{Embedding, Linear, RmsNorm, Tensor, add, affine, gelu_tanh, mul};

use crate::{
    Result,
    config::Sizes,
    decoder::{Extra, times},
    weights::Weights,
};

/// A second embedding, which has something of its own for each layer.
pub(in crate::models) struct PerLayer {
    embedding: Embedding,
    input: Linear,
    norm: RmsNorm,
    layers: usize,
    size: usize,
    /// For what `input` gives
    factor: f32,
}

impl PerLayer {
    /// `size` is for each layer.
    pub fn open(weights: &Weights, sizes: &Sizes, size: usize) -> Result<Self> {
        let (layers, hidden) = (sizes.layers, sizes.hidden);
        let table = [sizes.vocabulary, layers * size];
        let input = "model.per_layer_model_projection";
        Ok(Self {
            embedding: weights
                .embedding("model.embed_tokens_per_layer", table, 0)?
                .0,
            input: weights.linear(input, layers * size, hidden, false)?,
            norm: weights.rms_norm("model.per_layer_projection_norm", size, sizes.norm)?,
            layers,
            size,
            factor: 1.0 / (hidden as f32).sqrt(),
        })
    }

    /// For a model that does not change what its input layer gives.
    pub fn without_factor(mut self) -> Self {
        self.factor = 1.0;
        self
    }
}

impl Extra for PerLayer {
    /// The result is `[length, layers, size]`.
    fn forward(&self, tokens: &Tensor, x: &Tensor) -> nn::Result<Tensor> {
        let shape = [tokens.len(), self.layers, self.size];
        let known = affine(
            &self.embedding.forward(tokens)?,
            (self.size as f32).sqrt(),
            0.0,
        )?;
        let y = times(self.input.forward(x)?, self.factor)?;
        let y = self.norm.forward(&y.reshape(shape)?)?;
        affine(&add(&y, &known.reshape(shape)?)?, 0.5_f32.sqrt(), 0.0)
    }
}

/// Adds the part for one layer.
pub(in crate::models) struct AddExtra {
    gate: Linear,
    output: Linear,
    norm: RmsNorm,
}

impl AddExtra {
    pub fn open(weights: &Weights, name: &str, sizes: &Sizes, size: usize) -> Result<Self> {
        let (name, hidden) = (|part: &str| format!("{name}.{part}"), sizes.hidden);
        let norm = name("post_per_layer_input_norm");
        Ok(Self {
            gate: weights.linear(&name("per_layer_input_gate"), size, hidden, false)?,
            output: weights.linear(&name("per_layer_projection"), hidden, size, false)?,
            norm: weights.rms_norm(&norm, hidden, sizes.norm)?,
        })
    }

    pub fn forward(&self, x: &Tensor, index: usize, extra: &Tensor) -> nn::Result<Tensor> {
        add(x, &self.of_layer(x, index, extra)?)
    }

    /// What [`forward`](Self::forward) adds.
    pub fn of_layer(&self, x: &Tensor, index: usize, extra: &Tensor) -> nn::Result<Tensor> {
        let gate = gelu_tanh(&self.gate.forward(x)?)?;
        let extra = extra.slice(1, index..index + 1)?.reshape(gate.shape())?;
        let y = self.output.forward(&mul(&gate, &extra)?)?;
        self.norm.forward(&y)
    }
}
