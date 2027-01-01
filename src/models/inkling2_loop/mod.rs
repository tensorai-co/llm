//! Inkling 2 Mini from Thinking Machines. Its layers in the middle run several times, and each
//! time they also choose from what the last time gave.

mod attention;
mod config;
mod weights;

use nn::{
    DType, Linear, Pages, RmsNorm, Tensor, add, affine, cat, causal_conv1d, mul, rms_norm, softmax,
    sub, tanh, weighted_sum,
};

use self::{
    attention::{Attention, convolution},
    config::Config,
};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::{CallHeader, Headers, Part, messages},
    config::Settings,
    decoder::{FeedForward, Layer, LayerCache, Per, Room, Step, Sum},
    layers::Experts,
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "inkling2_loop",
    compared: &[
        "https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/5703cc202c340ac1bfcaa761345d5fd4cfc1d21c",
    ],
    build,
    gguf: None,
    pictures: None,
    format: |tokenizer| messages(tokenizer, &HEADERS),
};

/// The token after the header says what a message is.
const HEADERS: Headers = Headers {
    start: "<|message_model|>",
    opens: &[THINKING, "<|content_text|>", CALL],
    end: "<|end_message|>",
    reasoning: "<|message_model|><|content_thinking|>",
    text: "<|message_model|><|content_text|>",
    calls: CallHeader::Own(|name| {
        let header = format!("<|message_model|>{name}{CALL}");
        [
            header + &format!("{{\"name\":\"{name}\",\"args\":"),
            "}".into(),
        ]
    }),
    part: |header| match header {
        _ if header.ends_with(THINKING) => Part::Reasoning,
        _ if header.ends_with(CALL) => Part::Call,
        _ => Part::Text,
    },
};

const THINKING: &str = "<|content_thinking|>";
const CALL: &str = "<|content_invoke_tool_json|>";

/// Some vectors for each row, all of the same length, as `[rows, count, hidden]` in `F32`
struct Sources(Tensor);

/// One of them. `x` is `[rows, hidden]`.
fn source(x: &Tensor) -> nn::Result<Tensor> {
    let [rows, hidden] = [x.shape()[0], x.shape()[1]];
    rms_norm(&x.cast(DType::F32)?, None, 1e-6)?.reshape([rows, 1, hidden])
}

impl Sources {
    /// Those of earlier blocks, and `x`
    fn new(blocks: &[Tensor], x: &Tensor) -> nn::Result<Self> {
        let last = source(x)?;
        let all: Vec<_> = blocks.iter().chain([&last]).collect();
        Ok(Self(cat(&all, 1)?))
    }

    /// Mixes them, once for each of the learned `queries`, which are `[queries, hidden]`.
    fn choose(&self, queries: &Linear) -> nn::Result<Vec<Tensor>> {
        let &[rows, count, hidden] = self.0.shape() else {
            unreachable!("it has three dimensions");
        };
        let scores = queries.forward(&self.0.reshape([rows * count, hidden])?)?;
        let each = scores.shape()[1];
        let scores = affine(&scores, (hidden as f32).sqrt().recip(), 0.0)?;
        let scores = scores.reshape([rows, count, each])?.transpose(1, 2)?;
        let shares = softmax(&scores)?;
        let one = |i| weighted_sum(&self.0, &shares.slice(1, i..i + 1)?.reshape([rows, count])?);
        (0..each).map(one).collect()
    }
}

/// Mixes something into what goes into a part of a layer.
struct Gate {
    down: Linear,
    /// How much is forgotten, and how much is new
    up: Linear,
    eps: f32,
}

impl Gate {
    fn open(weights: &Weights, name: &str, config: &Config) -> Result<Self> {
        let (hidden, rank) = (config.sizes.hidden, config.rank);
        let down = weights.tensor(&format!("{name}.down_weight"), &[rank, 2 * hidden])?;
        let up = |part| {
            let name = format!("{name}.{part}_weight");
            weights.tensor_as(&name, &[hidden, rank], DType::F32)
        };
        Ok(Self {
            down: Linear::new(down, None),
            up: Linear::new(cat(&[&up("forget")?, &up("gain")?], 0)?, None),
            eps: config.sizes.norm.eps,
        })
    }

    fn forward(&self, x: &Tensor, new: &Tensor, dtype: DType) -> nn::Result<Tensor> {
        let hidden = x.shape()[1];
        let both = [rms_norm(x, None, self.eps)?, rms_norm(new, None, self.eps)?];
        let both = cat(&[&both[0], &both[1]], 1)?.cast(dtype)?;
        let small = self.down.forward(&both)?.cast(DType::F32)?;
        let shares = tanh(&self.up.forward(&small)?)?;
        let forgotten = mul(x, &shares.slice(1, 0..hidden)?)?;
        let gained = mul(new, &shares.slice(1, hidden..2 * hidden)?)?;
        add(&sub(x, &forgotten)?, &gained)
    }
}

struct One {
    attention: Attention,
    experts: Experts,
    /// For queries, keys and values. Layers with a window have only one.
    before_attention: Vec<RmsNorm>,
    before_experts: RmsNorm,
    /// Choose what goes into both parts. The first layer has nothing to choose from.
    choices: (Option<Linear>, Linear),
    /// After both parts
    short: [Tensor; 2],
    /// For queries, keys, values and the experts, in layers that run several times
    gates: Option<[Gate; 4]>,
    /// Whether what goes in is one more source for the layers from here on
    starts_block: bool,
    hidden: usize,
    dtype: DType,
}

impl One {
    fn open(weights: &Weights, index: usize, config: &Config) -> Result<Self> {
        let hidden = config.sizes.hidden;
        let name = |part: &str| format!("model.llm.layers.{index}.{part}");
        let norm = |part| exact_norm(weights, &name(part), config);
        let is_near = config.windows[index].is_some();
        let before_attention = if is_near {
            vec![norm("attn_norm")?]
        } else {
            vec![
                norm("q_input_norm")?,
                norm("k_input_norm")?,
                norm("v_input_norm")?,
            ]
        };
        let choice = |part: &str, number: usize, count: usize| -> Result<Linear> {
            let name = format!("model.llm.attn_res.{part}_queries.{number}");
            let shape = [count, hidden];
            let shape = if count == 1 { &shape[1..] } else { &shape[..] };
            let queries = weights.tensor_as(&name, shape, DType::F32)?;
            Ok(Linear::new(queries.reshape([count, hidden])?, None))
        };
        let count = before_attention.len();
        let before = index.checked_sub(1);
        let before = before.map(|number| choice("attn", number, count));
        let short = |part| convolution(weights, &[(name(part), hidden)], config.short);
        let gate = |part| Gate::open(weights, &name(&format!("controllers.{part}")), config);
        let gates = || Ok::<_, crate::Error>([gate("attn")?, gate("k")?, gate("v")?, gate("mlp")?]);
        let runs_again = config.middle.contains(&index) && config.times > 1;
        let layers = weights::experts(weights, &name("mlp.experts"), config)?;
        let experts = Experts::with(weights, &name("mlp"), &config.experts, layers)?;
        Ok(Self {
            attention: Attention::open(weights, &name("attn"), index, config)?,
            experts: experts.activation(config.activation),
            before_attention,
            before_experts: norm("mlp_norm")?,
            choices: (before.transpose()?, choice("mlp", index, 1)?),
            short: [short("attn_sconv")?, short("mlp_sconv")?],
            gates: runs_again.then(gates).transpose()?,
            starts_block: index.is_multiple_of(config.block),
            hidden,
            dtype: weights.dtype(),
        })
    }

    /// `new` are for the four parts of `gates`, if the layer runs again. `blocks` are the
    /// sources from earlier layers.
    fn forward(
        &self,
        x: &Tensor,
        blocks: &mut Vec<Tensor>,
        new: Option<&[Tensor]>,
        pages: &Pages,
        caches: &[LayerCache],
    ) -> nn::Result<Tensor> {
        let gates = self.gates.as_ref().zip(new);
        let start = x.cast(DType::F32)?;
        let mut inputs = match &self.choices.0 {
            Some(choices) => Sources::new(blocks, x)?.choose(choices)?,
            None => vec![start.clone()],
        };
        if let Some((gates, new)) = gates {
            let parts = gates[..3].iter().zip(new).enumerate();
            inputs = parts
                .map(|(i, (gate, new))| {
                    gate.forward(&inputs[i.min(inputs.len() - 1)], new, self.dtype)
                })
                .collect::<nn::Result<_>>()?;
        }
        // If all three are the same, there is only one, and one norm.
        let count = inputs.len().max(self.before_attention.len());
        let last = |i: usize, count: usize| i.min(count - 1);
        let inputs: Vec<_> = (0..count)
            .map(|i| {
                let norm = &self.before_attention[last(i, self.before_attention.len())];
                norm.forward(&inputs[last(i, inputs.len())])?
                    .cast(self.dtype)
            })
            .collect::<nn::Result<_>>()?;
        let inputs = [0, 1, 2].map(|i| &inputs[last(i, count)]);

        let [for_keys, after_attention] = &caches[1].parts;
        let y = self
            .attention
            .forward(inputs, pages, &caches[0], for_keys)?;
        let mix =
            |y: &Tensor, weight, state| causal_conv1d(&y.cast(DType::F32)?, weight, state, pages);
        let mut y = mix(&y, &self.short[0], after_attention)?;
        if self.starts_block {
            blocks.push(source(x)?);
        } else {
            y = add(&start, &y)?;
        }
        let mut z = Sources::new(blocks, &y)?.choose(&self.choices.1)?.remove(0);
        if let Some((gates, new)) = gates {
            z = gates[3].forward(&z, &new[3], self.dtype)?;
        }
        let z = self.before_experts.forward(&z)?.cast(self.dtype)?;
        let z = self.experts.forward(&z)?;
        let z = mix(&z, &self.short[1], &caches[2].parts[0])?;
        add(&y, &z)?.cast(self.dtype)
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        let device = self.short[0].device();
        let before = self.short[0].shape()[0] - 1;
        let state = |channels| {
            let shape = [room.sequences, before, channels];
            Tensor::zeros(shape, DType::F32, device)
        };
        let per = Per::Sequence;
        Ok(vec![
            self.attention.cache(room)?,
            LayerCache {
                per,
                parts: [self.attention.state(room)?, state(self.hidden)?],
            },
            LayerCache {
                per,
                parts: [state(self.hidden)?, state(0)?],
            },
        ])
    }
}

/// A norm for values in `F32`
fn exact_norm(weights: &Weights, name: &str, config: &Config) -> Result<RmsNorm> {
    let name = format!("{name}.weight");
    let weight = weights.tensor_as(&name, &[config.sizes.hidden], DType::F32)?;
    Ok(RmsNorm::new(weight, config.sizes.norm.eps))
}

/// The whole model
struct Inkling {
    /// After the embedding
    start: RmsNorm,
    layers: Vec<One>,
    middle: std::ops::Range<usize>,
    times: usize,
    /// For each layer in the middle: what its four gates get from the last time
    again: Vec<Linear>,
    /// Chooses what goes into the head.
    last: Linear,
}

impl Inkling {
    fn open(weights: &Weights, config: &Config) -> Result<Self> {
        let hidden = config.sizes.hidden;
        let open = |index| One::open(weights, index, config);
        let (middle, times) = (config.middle.clone(), config.times);
        let again = if times > 1 {
            let count = middle.len();
            let both = |part: &str| {
                let name = format!("model.llm.middle_cycle_cross_pass_{part}");
                let all = weights.tensor_as(&name, &[2 * count, hidden], DType::F32)?;
                Ok::<_, crate::Error>(all.reshape([count, 2, hidden])?)
            };
            // The first ones are for queries and the experts, and the others for keys and values.
            let (outer, inner) = (both("queries")?, both("kv_queries")?);
            let [first, last] = [outer.slice(1, 0..1)?, outer.slice(1, 1..2)?];
            let all = cat(&[&first, &inner, &last], 1)?;
            let one = |i| -> Result<Linear> {
                let queries = all.slice(0, i..i + 1)?.reshape([4, hidden])?;
                Ok(Linear::new(queries, None))
            };
            (0..count).map(one).collect::<Result<_>>()?
        } else {
            weights.ignore_parts(&["model.llm.middle_cycle_cross_pass_"]);
            Vec::new()
        };
        let last = "model.llm.attn_res.output_query";
        let last = weights.tensor_as(last, &[hidden], DType::F32)?;
        Ok(Self {
            start: exact_norm(weights, "model.llm.embed_norm", config)?,
            layers: (0..config.sizes.layers).map(open).collect::<Result<_>>()?,
            middle,
            times,
            again,
            last: Linear::new(last.reshape([1, hidden])?, None),
        })
    }

    /// The numbers of all layers in the order in which they run, each as often as it does
    fn in_order(&self) -> impl Iterator<Item = usize> {
        let middle = (0..self.times).flat_map(|_| self.middle.clone());
        let after = self.middle.end..self.layers.len();
        (0..self.middle.start).chain(middle).chain(after)
    }
}

/// How many caches a layer has each time
const CACHES: usize = 3;

impl Layer for Inkling {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let x = x.tensor()?;
        let dtype = x.dtype();
        let mut x = self.start.forward(&x.cast(DType::F32)?)?.cast(dtype)?;
        let mut caches = step.caches[index].chunks(CACHES);
        let mut blocks = Vec::new();
        let mut run =
            |x: &Tensor, layer: usize, blocks: &mut Vec<Tensor>, new: Option<&[Tensor]>| {
                let caches = caches.next().expect("each time has its own caches");
                self.layers[layer].forward(x, blocks, new, step.pages, caches)
            };
        for layer in 0..self.middle.start {
            x = run(&x, layer, &mut blocks, None)?;
        }
        let (start, before) = (x, blocks.clone());
        x = start.clone();
        for time in 0..self.times {
            // The first block of the last time is the same each time.
            let skipped = before.len() + 1;
            let last = (time > 0)
                .then(|| Sources::new(&blocks[skipped..], &x))
                .transpose()?;
            (x, blocks) = (start.clone(), before.clone());
            for (number, layer) in self.middle.clone().enumerate() {
                let new = last.as_ref().map(|last| last.choose(&self.again[number]));
                x = run(&x, layer, &mut blocks, new.transpose()?.as_deref())?;
            }
        }
        for layer in self.middle.end..self.layers.len() {
            x = run(&x, layer, &mut blocks, None)?;
        }
        let y = Sources::new(&blocks, &x)?.choose(&self.last)?.remove(0);
        Ok(y.cast(dtype)?.into())
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        let caches = self.in_order().map(|index| self.layers[index].cache(room));
        let caches: Vec<_> = caches.collect::<nn::Result<_>>()?;
        Ok(caches.into_iter().flatten().collect())
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let mut config = Config::read(settings)?;
    weights.rename(&[
        ("model.embed_tokens.", "model.llm.embed."),
        ("model.norm.", "model.llm.norm."),
        ("lm_head.", "model.llm.unembed."),
        (".gate.e_score_correction_bias", ".gate.bias"),
        (".weight_proj.weight", ".weight_proj"),
    ]);
    // For pictures, and for guessing several tokens at once
    weights.ignore_parts(&["model.visual.", "model.mtp.", "mtp."]);
    let whole = Inkling::open(weights, &config)?;
    let whole = std::cell::Cell::new(Some(whole));
    config.sizes.layers = 1; // with everything
    config.sizes.unused_rows = config.unused;
    config.sizes.unused_scores = config.unused;
    Decoder::build_layers(&config.sizes, weights, |_, _| {
        Ok(Box::new(whole.take().expect("there is only one layer")))
    })
}
