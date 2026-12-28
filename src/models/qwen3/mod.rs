//! Qwen3 from Alibaba, without experts.

mod config;

use nn::{Embedding, Linear, Tensor, rope_frequencies};

use self::config::Config;
use crate::{
    Decoder, Result,
    config::Settings,
    decoder::Layer,
    layers::{Attention, Gated},
    weights::Weights,
};

pub(super) fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings)?;
    let frequencies = rope_frequencies(config.head_dim, config.rope_base, weights.device())?;
    let table = [config.vocabulary, config.hidden];
    let embedding = weights.tensor("model.embed_tokens.weight", &table)?;
    let head = if config.tied {
        // Some files have a second copy.
        weights.ignore("lm_head.weight");
        embedding.clone()
    } else {
        weights.tensor("lm_head.weight", &table)?
    };
    let layers: Result<_> = (0..config.layers)
        .map(|index| layer(&config, weights, &frequencies, index))
        .collect();
    Ok(Decoder {
        embedding: Embedding::new(embedding),
        layers: layers?,
        norm: weights.rms_norm("model.norm", config.hidden, config.eps)?,
        head: Linear::new(head, None),
        device: weights.device().clone(),
        vocabulary: config.vocabulary,
        context: config.context,
    })
}

fn layer(config: &Config, weights: &Weights, frequencies: &Tensor, index: usize) -> Result<Layer> {
    let Config {
        hidden,
        inner,
        heads,
        key_heads,
        head_dim,
        eps,
        ..
    } = *config;
    let name = |part: &str| format!("model.layers.{index}.{part}");
    let linear = |part: &str, out, r#in| weights.linear(&name(part), out, r#in);
    let norm = |part: &str, size| weights.rms_norm(&name(part), size, eps);

    let attention = Attention {
        query: linear("self_attn.q_proj", heads * head_dim, hidden)?,
        key: linear("self_attn.k_proj", key_heads * head_dim, hidden)?,
        value: linear("self_attn.v_proj", key_heads * head_dim, hidden)?,
        output: linear("self_attn.o_proj", hidden, heads * head_dim)?,
        norms: Some((
            norm("self_attn.q_norm", head_dim)?,
            norm("self_attn.k_norm", head_dim)?,
        )),
        frequencies: frequencies.clone(),
        heads,
        key_heads,
        head_dim,
        dtype: weights.dtype(),
    };
    let feed_forward = Gated {
        gate: linear("mlp.gate_proj", inner, hidden)?,
        up: linear("mlp.up_proj", inner, hidden)?,
        down: linear("mlp.down_proj", hidden, inner)?,
    };
    Ok(Layer {
        mixer_norm: norm("input_layernorm", hidden)?,
        mixer: Box::new(attention),
        feed_forward_norm: norm("post_attention_layernorm", hidden)?,
        feed_forward: Box::new(feed_forward),
    })
}
