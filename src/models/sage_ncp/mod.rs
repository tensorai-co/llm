//! Sage NCP from Shanghai AI Laboratory. It guesses the next group of tokens as a whole, as a
//! concept, before it guesses each token.

mod config;
mod route;
mod stack;

use nn::{
    DType, Linear, Pages, RmsNorm, Sequence, Tensor, add, affine, cat, causal_conv1d, embedding,
    matmul,
};

use self::{config::Config, route::sources, stack::Stack};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    decoder::{Layer, LayerCache, Per, Room, Step, Sum},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "sage_ncp",
    compared: &[
        "https://huggingface.co/internlm/Sage-NCP-Preview-9B-Instruct/tree/f0e1098a4e23dda6a0d7ad326cb4bd994b79cf5a",
    ],
    build,
    gguf: None,
    pictures: None,
    format: think,
};

/// The whole model. The first stack reads tokens. The second one reads groups of them, and
/// gives a concept for each. The last one reads both.
struct Sage {
    tokens: Stack,
    groups: Stack,
    both: Stack,
    /// After the first two stacks
    norms: [RmsNorm; 2],
    /// Scores for the entries of all tables, next to each other
    scores: Linear,
    /// `[tables, entries, hidden / tables]`
    tables: Tensor,
    /// For what the last stack gets from the first one, and from the concepts
    mixed: [RmsNorm; 2],
    /// Makes one row for each group of tokens: the mean
    mean: Tensor,
    /// For tokens that are before the end of the first group
    nothing: Tensor,
    /// How many tokens are a group
    size: usize,
    hidden: usize,
    eps: f32,
}

/// Which groups of tokens end in a step
struct Groups {
    /// The step for the groups, if there are any
    pages: Option<Pages>,
    /// The last token of each one
    ends: Vec<i32>,
    /// For each token, the last group that has ended. First comes the row for none, then those
    /// of earlier steps for each sequence, and then the new ones.
    of_tokens: Vec<i32>,
    /// The states of all sequences
    states: Vec<i32>,
    /// The states of those where a group ends, and their last one among the new ones
    changed: [Vec<i32>; 2],
}

impl Groups {
    fn new(pages: &Pages, size: usize) -> nn::Result<Self> {
        let sequences = pages.sequences();
        let (mut steps, mut ends) = (Vec::new(), Vec::new());
        let (mut of_tokens, mut changed) = (Vec::new(), [Vec::new(), Vec::new()]);
        let mut start = 0;
        for (number, sequence) in sequences.iter().enumerate() {
            let (cached, new) = (sequence.cached, sequence.new);
            let (before, after) = (cached / size, (cached + new) / size);
            let first = ends.len();
            ends.extend(
                (before..after).map(|group| (start + (group + 1) * size - 1 - cached) as i32),
            );
            of_tokens.extend((cached..cached + new).map(|position| {
                let row = match (position + 1) / size {
                    0 => 0,
                    done if done <= before => 1 + number,
                    done => 1 + sequences.len() + first + done - before - 1,
                };
                row as i32
            }));
            if after > before {
                // The groups use a part of the same pages.
                let count = after.div_ceil(pages.page_length());
                steps.push(Sequence {
                    pages: sequence.pages[..count].to_vec(),
                    cached: before,
                    new: after - before,
                    state: sequence.state,
                    sees_ahead: false,
                });
                changed[0].push(sequence.state as i32);
                changed[1].push(ends.len() as i32 - 1);
            }
            start += new;
        }
        let device = pages.slots().device();
        let new = |steps: &[Sequence]| Pages::new(pages.page_length(), steps, device);
        Ok(Self {
            pages: (!steps.is_empty()).then(|| new(&steps)).transpose()?,
            ends,
            of_tokens,
            states: sequences
                .iter()
                .map(|sequence| sequence.state as i32)
                .collect(),
            changed,
        })
    }
}

impl Sage {
    fn open(weights: &Weights, config: &Config) -> Result<Self> {
        let hidden = config.sizes.hidden;
        let [first, second, _] = config.stacks.map(|layers| 1 + layers / config.block);
        let norm = |name| weights.rms_norm(name, hidden, config.norm);
        let plain = |part: &str| {
            let name = format!("model.fusion_{part}_norm.weight");
            weights.tensor_as(&name, &[hidden], DType::F32)
        };
        let share = weights.tensor_as("model.fusion_alpha", &[], DType::F32)?;
        let concepts = affine(&plain("repeated")?, share.to_vec::<f32>()?[0], 0.0)?;
        let eps = config.norm.eps;

        let [tables, entries] = config.tables;
        let heads = (0..tables).map(|table| (format!("model.prediction_heads.{table}"), entries));
        let heads: Vec<_> = heads.collect();
        let shape = [entries, hidden / tables];
        let table = |index| weights.tensor(&format!("model.codebooks.{index}"), &shape);
        let all: Vec<_> = (0..tables).map(table).collect::<Result<_>>()?;
        let all = cat(&all.iter().collect::<Vec<_>>(), 0)?;
        weights.ignore("model.concept_vq_pred_norm.weight"); // for training

        let (size, device) = (config.tokens, weights.device());
        let mean = vec![1.0 / size as f32; size * hidden * (1 + first)];
        let mean = Tensor::from_slice(&mean, [size, hidden * (1 + first)], device)?;
        Ok(Self {
            tokens: Stack::open(weights, "encoder", config, &[])?,
            groups: Stack::open(weights, "predictor", config, &[first])?,
            both: Stack::open(weights, "decoder", config, &[first, second])?,
            norms: [
                norm("model.encoder.final_norm")?,
                norm("model.predictor.final_norm")?,
            ],
            scores: weights.joined(&heads, hidden, true)?,
            tables: all.reshape([tables, entries, hidden / tables])?,
            mixed: [
                RmsNorm::new(plain("encoder")?, eps),
                RmsNorm::new(concepts, eps),
            ],
            mean: mean.cast(weights.dtype())?,
            nothing: Tensor::zeros([1, hidden * (1 + second)], weights.dtype(), device)?,
            size,
            hidden,
            eps,
        })
    }

    /// The concept for each group, from what the second stack gives
    fn concepts(&self, x: &Tensor) -> nn::Result<Tensor> {
        let [tables, entries, _] = *self.tables.shape() else {
            unreachable!("it has three dimensions")
        };
        let groups = x.shape()[0];
        let scores = self.scores.forward(x)?.reshape([groups, tables, entries])?;
        let y = matmul(&scores.transpose(0, 1)?, &self.tables)?;
        y.transpose(0, 1)?.reshape([groups, self.hidden])
    }

    /// Cuts rows of several vectors, which are next to each other.
    fn parts(&self, x: &Tensor) -> nn::Result<Vec<Tensor>> {
        let parts = (0..x.shape()[1]).step_by(self.hidden);
        parts
            .map(|start| x.slice(1, start..start + self.hidden))
            .collect()
    }
}

impl Layer for Sage {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let x = x.tensor()?;
        let (pages, caches, device) = (step.pages, &step.caches[index], x.device());
        let (rest, caches) = caches.split_at(1);
        let (of_tokens, caches) = caches.split_at(self.tokens.len());
        let (of_groups, of_both) = caches.split_at(self.groups.len());
        let [recent, last] = &rest[0].parts;

        let (y, kept) = self.tokens.forward(&x, &[], None, pages, of_tokens)?;
        let y = self.norms[0].forward(&y)?;

        let groups = Groups::new(pages, self.size)?;
        let ids = |ids: &[i32]| Tensor::from_slice(ids, [ids.len()], device);
        // The mean of the last tokens, which is that of a group where one ends
        let rows: Vec<_> = std::iter::once(&y).chain(&kept).collect();
        let means = causal_conv1d(&cat(&rows, 1)?, &self.mean, recent, pages)?;
        let mut table = vec![
            self.nothing.clone(),
            embedding(&ids(&groups.states)?, last)?,
        ];
        if let Some(pages) = &groups.pages {
            let means = self.parts(&embedding(&ids(&groups.ends)?, &means)?)?;
            let others = sources(&means[1..], self.eps)?;
            let stack = &self.groups;
            let (y, mut kept) = stack.forward(&means[0], &[&others], None, pages, of_groups)?;
            kept.insert(0, self.concepts(&self.norms[1].forward(&y)?)?);
            let new = cat(&kept.iter().collect::<Vec<_>>(), 1)?;
            let [states, rows] = &groups.changed;
            last.index_copy(0, &ids(states)?, &embedding(&ids(rows)?, &new)?)?;
            table.push(new);
        }
        let table = cat(&table.iter().collect::<Vec<_>>(), 0)?;
        let from_groups = self.parts(&embedding(&ids(&groups.of_tokens)?, &table)?)?;

        let (concept, from_groups) = from_groups.split_first().expect("the concept is there");
        let y = add(
            &self.mixed[0].forward(&y)?,
            &self.mixed[1].forward(concept)?,
        )?;
        let others = [sources(&kept, self.eps)?, sources(from_groups, self.eps)?];
        let others = [&others[0], &others[1]];
        let (y, _) = self
            .both
            .forward(&y, &others, Some(concept), pages, of_both)?;
        Ok(y.into())
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        let (dtype, device) = (self.mean.dtype(), self.mean.device());
        let empty = |shape: &[usize]| Tensor::zeros(shape, dtype, device);
        let (rows, last) = (self.mean.shape()[1], self.nothing.shape()[1]);
        let mut caches = vec![LayerCache {
            per: Per::Sequence,
            parts: [
                empty(&[room.sequences, self.size - 1, rows])?,
                empty(&[room.sequences, last])?,
            ],
        }];
        for stack in [&self.tokens, &self.groups, &self.both] {
            caches.extend(stack.cache(room)?);
        }
        Ok(caches)
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let mut config = Config::read(settings, weights.device())?;
    weights.rename(&[
        ("model.norm.", "model.decoder.final_norm."),
        (".attention.norm.", ".attention.out_norm."),
        (".q_a_proj.", ".q_down."),
        (".q_a_layernorm.", ".q_norm."),
        (".q_b_proj.", ".q_up."),
        (".kv_a_proj_with_mqa.", ".kv_down."),
        (".kv_a_layernorm.", ".kv_norm."),
        (".kv_b_proj.", ".kv_up."),
        (".o_proj.", ".out_proj."),
    ]);
    config.sizes.layers = 1; // with all stacks
    Decoder::build_layers(&config.sizes, weights, |_, _| {
        Ok(Box::new(Sage::open(weights, &config)?))
    })
}
