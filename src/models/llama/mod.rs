//! Llama 1 to 3 from Meta. Many other publishers use the same layout.

mod config;

use self::config::Config;
use super::{ModelKind, gpt_oss};
use crate::{
    Decoder, Result,
    chat::think,
    config::Settings,
    layers::{Attention, Gated},
    weights::{Names, Weights},
};

pub(super) const MODEL: ModelKind = ModelKind {
    model_type: "llama",
    compared: &[
        "https://huggingface.co/skt/A.X-3.1/tree/1d994491339bc7087a7735796bb1dda40c2b0826",
        "https://huggingface.co/Nanbeige/Nanbeige4.3-33B-FP8/tree/0b1acaa19bae10fec482600ada7c9defcb7c4884",
        "https://huggingface.co/llm-jp/llm-jp-4.2-8b-thinking/tree/505077473272386be3de44eea539cb3fbda72dc3",
        "https://huggingface.co/JetBrains/Mellum-4b-base/tree/83cce2605fbdf6a3868627e9b0a5924e0072b94d",
        "https://huggingface.co/OpenLLM-Korea/HyperCLOVAX-SEED-Text-Instruct-1.5B/tree/13591b1f42b96a5834639578935f987a8b4bf6d8",
        "https://huggingface.co/openbmb/MiniCPM5-2B/tree/d51d4c66ed6602a87bb6db31e61f0517e04cac22",
        "https://huggingface.co/openbmb/MiniCPM5-1B/tree/ac83f813ba7da263c51a9f3ec37c2072597e54af",
        "https://huggingface.co/Nanbeige/Nanbeige4.1-3B/tree/9c4555c37921c0982af8fffeee1e0a6e6b953c4f",
        "https://huggingface.co/Nanbeige/Nanbeige4-3B-Thinking-2511/tree/396a1fb7a5e1a87941b321b4da85bc510b424d00",
        "https://huggingface.co/trillionlabs/Tri-7B/tree/94e2cc881102428ab9be3df2366a09ac928c2c82",
        "https://huggingface.co/skt/A.X-3.1-Light/tree/9b41bb2406472634d8812c0b8931fa40fa9a6c3a",
        "https://huggingface.co/kakaocorp/kanana-1.5-8b-instruct-2505/tree/c963a5f4f6496c749f94064a20b33028b0db9f19",
        "https://huggingface.co/ByteDance-Seed/Seed-Coder-8B-Instruct/tree/1c5af72afa21c22c9272a0b60a3a404195e88fcd",
        "https://huggingface.co/trillionlabs/Tri-1.9B-Base/tree/08598ff6e3f2a00bd7fc7cd48eb3aa3d68424e4f",
        "https://huggingface.co/trillionlabs/Tri-0.5B-Base/tree/48b5dbae69295173c78089588f0d0e869ea0927e",
        "https://huggingface.co/yandex/YandexGPT-5-Lite-8B-instruct/tree/b556811768376b46c69caab60c4d1b69df9faaa1",
        "https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/tree/6a6f4aa4197940add57724a7707d069478df56b1",
        "https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674",
        "https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B/tree/3da5046fb0195d14f2497de198136987d35fd644",
        "https://huggingface.co/kakaocorp/kanana-1.5-2.1b-instruct-2505/tree/7df4bc35ccd610e451809d7106e1c3cf82bfd44c",
        "https://huggingface.co/tiiuae/Falcon-E-3B-Instruct/tree/deeb1e557f4eee27f0ebb2389604b8a67c56a74b",
        "https://huggingface.co/tiiuae/Falcon-E-1B-Instruct/tree/d20167318084c330b205e221eceed19354197bdc",
    ],
    build,
    gguf: Some(Names {
        arch: &["llama"],
        parts: &[],
        is_turned: true,
    }),
    pictures: None,
    // LLM-jp 4 answers in the same way as gpt-oss.
    format: |tokenizer| match tokenizer.token_to_id("<|channel|>") {
        Some(_) => gpt_oss::chat::open(tokenizer),
        None => think(tokenizer),
    },
};

pub(super) fn build(settings: Settings, weights: &Weights) -> Result<Decoder> {
    let config = Config::read(settings, weights.device())?;
    Decoder::build(&config.sizes, weights, |_, name| {
        // Old files have it, but it follows from the settings.
        weights.ignore(&format!("{name}.self_attn.rotary_emb.inv_freq"));
        let attention = format!("{name}.self_attn");
        let attention = Attention::open(weights, &attention, config.attention.clone())?;
        let mlp = format!("{name}.mlp");
        let gated = Gated::open(weights, &mlp, config.sizes.hidden, config.inner)?;
        Ok((Box::new(attention), Box::new(gated)))
    })
}
