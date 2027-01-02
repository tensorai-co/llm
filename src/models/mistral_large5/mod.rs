//! NemoChonk from Mistral and NVIDIA. Several streams go from layer to layer, most layers use
//! linear attention, and the others look only at the tokens that an index finds. Nothing knows
//! the position of a token.

mod config;
mod delta;
mod experts;
mod index;
mod streams;

use nn::{Tensor, cat};

use self::{
    config::{Config, Look, Next},
    delta::Delta,
    experts::{Experts, two_layers},
    index::Index,
    streams::{Reader, Writer},
};
use super::ModelKind;
use crate::{
    Decoder, Result,
    chat::between,
    config::Settings,
    decoder::{FeedForward, Layer, LayerCache, Mixer, Room, Step, Sum},
    layers::{Attention, Plain},
    weights::Weights,
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "mistral_large5",
    compared: &[
        "https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18",
    ],
    build,
    gguf: None,
    pictures: None,
    format: |tokenizer| between(tokenizer, ["[THINK]", "[/THINK]"], false),
};

enum Mixing {
    Linear(Box<Delta>),
    /// At what the index finds
    Chosen(Box<(Attention, Index)>),
}

enum After {
    Nothing,
    Plain(Box<(Part, Plain)>),
    /// The experts also read the streams before the mixer has changed them.
    Experts(Box<(Part, Reader, Experts)>),
}

/// What a part of a layer gets from the streams, and gives back to them
struct Part {
    reader: Reader,
    writer: Writer,
}

impl Part {
    fn run(
        &self,
        all: &Tensor,
        part: impl FnOnce(&Tensor) -> nn::Result<Tensor>,
    ) -> nn::Result<Tensor> {
        self.writer.forward(all, &part(&self.reader.forward(all)?)?)
    }
}

struct Mistral {
    part: Part,
    mixing: Mixing,
    after: After,
    /// How many streams the first layer makes
    start: Option<usize>,
    /// The last layer puts them together.
    end: Option<Reader>,
}

impl Layer for Mistral {
    fn forward(&self, x: Sum, index: usize, step: &Step) -> nn::Result<Sum> {
        let mut before = x.tensor()?;
        if let Some(count) = self.start {
            before = cat(&vec![&before; count], 1)?;
        }
        let caches = &step.caches[index];
        let all = self.part.run(&before, |x| match &self.mixing {
            Mixing::Linear(layer) => layer.forward(x, step.pages, &caches[0]),
            Mixing::Chosen(both) => {
                let (attention, index) = &**both;
                let chosen = index.choose(x, step.pages, &caches[1])?;
                attention.forward_chosen(x, step.pages, &caches[0], chosen)
            }
        })?;
        let all = match &self.after {
            After::Nothing => all,
            After::Plain(both) => both.0.run(&all, |x| both.1.forward(x))?,
            After::Experts(all_of_it) => {
                let (part, reader, experts) = &**all_of_it;
                let early = reader.forward(&before)?;
                part.run(&all, |x| experts.forward(&early, x))?
            }
        };
        Ok(match &self.end {
            Some(end) => end.forward(&all)?,
            None => all,
        }
        .into())
    }

    fn cache(&self, room: Room) -> nn::Result<Vec<LayerCache>> {
        Ok(match &self.mixing {
            Mixing::Linear(layer) => vec![layer.cache(room)?],
            Mixing::Chosen(both) => vec![both.0.cache(room)?, both.1.cache(room)?],
        })
    }
}

fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings)?;
    weights.rename(&[
        ("model.embed_tokens", "tok_embeddings"),
        ("lm_head", "output"),
        ("model.", ""),
        ("q_proj", "wq"),
        ("k_proj", "wk"),
        ("v_proj", "wv"),
        ("o_proj", "wo"),
        ("gate.e_score_correction_bias", "router_biases"),
    ]);
    weights.ignore_parts(&[
        "mtp",
        "patch_merger.",
        "pre_mm_projector_norm.",
        "vision_encoder.",
        "vision_language_adapter.",
    ]);
    // How to round the weights to 8 bits. Here, they stay as they are.
    weights.ignore_ends(".qscale_weight");
    weights.number_layers(config.numbers.clone());
    let sizes = &config.sizes;
    let (streams, both) = (config.streams, (sizes.hidden, sizes.norm));
    let part = |number: usize, part: &str| -> Result<_> {
        let name = format!("model.layers.{number}.{part}");
        let logit = format!("{name}_connection.reader.read_logit");
        let names = [&logit[..], &format!("{name}_norm")];
        Ok(Part {
            reader: Reader::open(weights, names, streams, both)?,
            writer: Writer::open(weights, &format!("{name}_connection.writer"), streams)?,
        })
    };
    Decoder::build_layers(sizes, weights, |index, _| {
        let block = config.blocks[index];
        let mixer = format!("model.layers.{}.attention", block.number);
        let mixing = match block.look {
            Look::Linear => {
                let delta = Delta::open(weights, &mixer, config.delta, both)?;
                Mixing::Linear(Box::new(delta))
            }
            Look::Chosen => {
                let attention = Attention::open(weights, &mixer, config.attention.clone())?;
                let index = format!("{mixer}.indexer");
                let index = Index::open(weights, &index, config.index, sizes.hidden)?;
                Mixing::Chosen(Box::new((attention, index)))
            }
        };
        let limit = config.limit;
        let after = match block.next {
            Next::Nothing => After::Nothing,
            Next::Plain(number) => {
                let name = format!("model.layers.{number}.ffn.ffn");
                let layers = two_layers(weights, &name, [sizes.hidden, config.inner], limit)?;
                After::Plain(Box::new((part(number, "ffn")?, layers)))
            }
            Next::Experts(number) => {
                let name = format!("model.layers.{number}");
                let names = ["shortcut_moe_reader.read_logit", "shortcut_moe_pre_norm"];
                let [logit, norm] = names.map(|part| format!("{name}.{part}"));
                let reader = Reader::open(weights, [&logit, &norm], streams, both)?;
                let experts = Experts::open(weights, &name, config.experts, both, limit)?;
                After::Experts(Box::new((part(number, "ffn")?, reader, experts)))
            }
        };
        let end = || {
            let names = ["model.wide_residual_readout.read_logit", "model.norm"];
            Reader::open(weights, names, streams, both)
        };
        Ok(Box::new(Mistral {
            part: part(block.number, "attention")?,
            mixing,
            after,
            start: (index == 0).then_some(streams.count),
            end: (index + 1 == sizes.layers).then(end).transpose()?,
        }))
    })
}
