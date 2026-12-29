# Publishers and their models

Which open models there are, and whether `llm` can run them. There is one file for each
publisher, the company or lab that trained the models.

The lists try to be complete. A model is in them if it

- appeared in **2025 or later,**
- is an **original** from the publisher, not a changed model of somebody else, and
- writes **text,** one token after the other. It may also read pictures or sound.

There is **one entry for each model and size.** The base model, the chat model, later
updates with only a new date, and compressed copies are the same entry. Not in the lists
are models for one special purpose, such as medicine or safety, and small experiments.

The lists are a map, not a promise. [MODELS.md](../MODELS.md) shows how close the results
of the compared models are.

## What the files say

```yaml
  - name: Qwen3.5-9B
    page: Qwen/Qwen3.5-9B        # on Hugging Face
    added: 2026-02-27            # when the page appeared
    type: qwen3_5                # the name of its folder in src/models
    parameters: 9.65B            # in the files, with parts for pictures and sound
    context: 262144              # the most tokens, as in config.json
    layers: [full_attention, linear_attention]
    weights: [BF16, FP8]         # formats from the publisher
    support: planned
```

| Support | Meaning |
|---|---|
| `compared` | Gives the same results as Transformers |
| `untested` | `llm` knows its type and all of its settings, but nobody has compared it |
| `planned` | Does not open yet |

Some entries have more: `experts` is their number in each layer, `gated` means that
Hugging Face asks you to accept terms before a download, and `unknown_settings` are the
reason why `llm` refuses a model although it has code for the type.

**Everything comes from the publisher's own files.** What they don't say is left out:
`layers` is only there if `config.json` lists them. So a model without it can still have
unusual layers.

## Add a model

```sh
python docs/publishers/facts.py Qwen/Qwen3.5-9B    # prints its entry
UPDATE_DOCS=1 cargo test --test publishers          # checks the files, writes the overview
```

<!-- written by tests/publishers.rs -->

**354 models from 59 publishers:** 14 compared, 28 untested, 312 planned.

## With code

| Model | Type | Support |
|---|---|---|
| [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) | `qwen3_5` | compared |
| [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | `qwen3_5` | compared |
| [Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) | `qwen3_5_moe` | compared |
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | `qwen3_5` | compared |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | `qwen3_5` | compared |
| [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | `qwen3_5` | compared |
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | `qwen3_5` | compared |
| [Qwen3-30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8) | `qwen3_moe` | compared |
| [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | `qwen3` | compared |
| [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | `qwen3` | compared |
| [Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B) | `qwen3` | compared |
| [Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | `qwen3` | compared |
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | `qwen3` | compared |
| [gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | `gpt_oss` | compared |
| [Qwen3.8-2.4T-A95B](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) | `qwen3_5_moe` | untested |
| [Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) | `qwen3_5_moe` | untested |
| [Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) | `qwen3_5` | untested |
| [Qwen3.5-122B-A10B](https://huggingface.co/Qwen/Qwen3.5-122B-A10B) | `qwen3_5_moe` | untested |
| [Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) | `qwen3_5_moe` | untested |
| [Qwen3-Coder-Next](https://huggingface.co/Qwen/Qwen3-Coder-Next) | `qwen3_next` | untested |
| [Qwen3-Next-80B-A3B](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) | `qwen3_next` | untested |
| [Qwen3-Coder-30B-A3B](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct) | `qwen3_moe` | untested |
| [Qwen3-Coder-480B-A35B](https://huggingface.co/Qwen/Qwen3-Coder-480B-A35B-Instruct) | `qwen3_moe` | untested |
| [Qwen3-32B](https://huggingface.co/Qwen/Qwen3-32B) | `qwen3` | untested |
| [Qwen3-235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B) | `qwen3_moe` | untested |
| [QwQ-32B](https://huggingface.co/Qwen/QwQ-32B) | `qwen2` | untested |
| [Seed-Coder-8B](https://huggingface.co/ByteDance-Seed/Seed-Coder-8B-Instruct) | `llama` | untested |
| [K2-V2](https://huggingface.co/IFM/K2-V2-Instruct) | `llama` | untested |
| [kanana-2-3b](https://huggingface.co/kakaocorp/kanana-2-3b-instruct) | `qwen3` | untested |
| [kanana-1.5-8b](https://huggingface.co/kakaocorp/kanana-1.5-8b-instruct-2505) | `llama` | untested |
| [kanana-1.5-2.1b](https://huggingface.co/kakaocorp/kanana-1.5-2.1b-instruct-2505) | `llama` | untested |
| [Nanbeige4.1-3B](https://huggingface.co/Nanbeige/Nanbeige4.1-3B) | `llama` | untested |
| [Nanbeige4-3B](https://huggingface.co/Nanbeige/Nanbeige4-3B-Thinking-2511) | `llama` | untested |
| [gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b) | `gpt_oss` | untested |
| [MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B) | `llama` | untested |
| [MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B) | `llama` | untested |
| [A.X-3.1](https://huggingface.co/skt/A.X-3.1) | `llama` | untested |
| [A.X-3.1-Light](https://huggingface.co/skt/A.X-3.1-Light) | `llama` | untested |
| [Tri-7B](https://huggingface.co/trillionlabs/Tri-7B) | `llama` | untested |
| [Tri-1.9B](https://huggingface.co/trillionlabs/Tri-1.9B-Base) | `llama` | untested |
| [Tri-0.5B](https://huggingface.co/trillionlabs/Tri-0.5B-Base) | `llama` | untested |
| [YandexGPT-5-Lite-8B](https://huggingface.co/yandex/YandexGPT-5-Lite-8B-instruct) | `llama` | untested |

## Refused because of a setting

`llm` has code for the type, but does not know these settings:

| Model | Type | Settings |
|---|---|---|
| [Mellum-4b](https://huggingface.co/JetBrains/Mellum-4b-base) | `llama` | `max_sequence_length` |
| [Nanbeige4.3-33B](https://huggingface.co/Nanbeige/Nanbeige4.3-33B) | `llama` | `ffn_hidden_size`, `rotary_base`, `seq_length`, `num_query_groups`, `kv_channels` |
| [HyperCLOVAX-SEED-Text-Instruct-0.5B](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B) | `llama` | `end_token_id` |
| [Falcon-E-3B](https://huggingface.co/tiiuae/Falcon-E-3B-Instruct) | `llama` | `quantization_config`, `is_bitnet_config` |
| [Falcon-E-1B](https://huggingface.co/tiiuae/Falcon-E-1B-Instruct) | `llama` | `quantization_config`, `is_bitnet_config` |

## Types without code

There are 142. These are used by at least four models:

| Type | Models | |
|---|---|---|
| `granite` | 10 | granite-4.2-8b, granite-4.2-3b, granite-4.2-30b, granite-4.1-8b, granite-4.1-3b, granite-4.1-30b, granite-3.3-8b, granite-3.3-2b, granite-3.2-8b, granite-3.2-2b |
| `bailing_hybrid` | 9 | Ling-3.3-flash, Ling-3.2-flash, Ling-3.2-air, Ling-3.1-flash, Ling-3.0-tiny, Ling-3.0-flash, Ling-2.6-1T, Ling-2.6-flash, Ling-2.5-1T |
| `deepseek_v3` | 8 | academic-ds-9B, DeepSeek-V3.1, DeepSeek-V3-0324, DeepSeek-R1, kanana-2-30b-a3b, Moonlight-16B-A3B, GigaChat3.1-702B-A36B, GigaChat3.1-10B-A1.8B |
| `granitemoehybrid` | 8 | granite-4.0-h-350m, granite-4.0-h-1b, granite-4.0-350m, granite-4.0-1b, granite-4.0-micro, granite-4.0-h-tiny, granite-4.0-h-small, granite-4.0-h-micro |
| `lfm2` | 8 | LFM2.5-2.6B, LFM2.5-230M, LFM2.5-350M, LFM2.5-1.2B, LFM2-2.6B, LFM2-700M, LFM2-350M, LFM2-1.2B |
| `falcon_h1` | 7 | Falcon-H1-Tiny-90M, Falcon-H1-7B, Falcon-H1-3B, Falcon-H1-34B, Falcon-H1-1.5B-Deep, Falcon-H1-1.5B, Falcon-H1-0.5B |
| `bailing_moe` | 6 | Ling-1T, Ling-flash-2.0, Ling-mini-2.0, Ling-lite-1.5, Ling-plus, Ling-lite |
| `k2_horizon` | 6 | K2-Horizon-MoVA-36B-A4B, K2-Horizon-7B, K2-Horizon-375B-A23B, K2-Horizon-32B, K2-Horizon-3.7B, K2-Horizon-0.9B |
| `ministral3` | 6 | Mistral-Medium-3.5-128B, Devstral-Small-2-24B, Devstral-2-123B, Ministral-3-8B, Ministral-3-3B, Ministral-3-14B |
| `nemotron_h` | 6 | Nemotron-3.5-Lightning-30B-A3B, Nemotron-3-Ultra-550B-A55B, Nemotron-3-Super-120B-A12B, Nemotron-3-Nano-4B, Nemotron-3-Nano-30B-A3B, Nemotron-Nano-9B-v2 |
| `apertus` | 5 | Apertus-v1.1-1.5B, Apertus-v1.1-4B, Apertus-v1.1-0.5B, Apertus-70B, Apertus-8B |
| `gemma3` | 5 | gemma-3-270m, gemma-3-1b, gemma-3-27b, gemma-3-12b, gemma-3-4b |
| `jamba` | 5 | Jamba2-Mini, Jamba2-3B, Jamba-Reasoning-3B, Jamba-Large-1.7, Jamba-Mini-1.7 |
| `olmicro` | 5 | olmicro-810m, olmicro-450m, olmicro-275m, olmicro-2.7b, olmicro-1.4b |
| `gemma4` | 4 | gemma-4-31B, gemma-4-26B-A4B, gemma-4-E4B, gemma-4-E2B |
| `glm4_moe` | 4 | GLM-4.7, GLM-4.6, GLM-4.5-Air, GLM-4.5 |
| `glm_moe_dsa` | 4 | GLM-5.3, GLM-5.2, GLM-5.1, GLM-5 |
| `hunyuan_v1_dense` | 4 | Hunyuan-7B, Hunyuan-4B, Hunyuan-1.8B, Hunyuan-0.5B |
| `kimi_k2` | 4 | Kimi-K2.7-Code, Kimi-K2.6, Kimi-K2.5, Kimi-K2 |
| `laguna` | 4 | Laguna-S-2.1, Laguna-XS-2.1, Laguna-M.1, Laguna-XS.2 |
| `lfm2_moe` | 4 | LFM2.5-24B-A2B, LFM2.5-8B-A1B, LFM2-24B-A2B, LFM2-8B-A1B |
| `mimo_v2` | 4 | MiMo-V2.6-Pro, MiMo-V2.6-Flash, MiMo-V2.5-Pro, MiMo-V2.5 |
| `minimax_m2` | 4 | MiniMax-M2.7, MiniMax-M2.5, MiniMax-M2.1, MiniMax-M2 |
| `mistral` | 4 | Magistral-Small, Mistral-Small-3.2-24B, Mistral-Small-3.1-24B, Mistral-Small-3-24B |
| `plamo2` | 4 | plamo-2.1-2b, plamo-2.1-8b, plamo-2-8b, plamo-2-1b |
| `spark2_5` | 4 | Spark-X2.6-4B, Spark-X2.6-1.7B, Spark-X2.5-4B, Spark-X2.5-1.7B |

## Publishers

| Publisher | Models | Newest | Added |
|---|---|---|---|
| [Ai2](ai2.yaml) | 13 | Olmo-Research-Preview-72B-A4B | 2026-12-15 |
| [AI21](ai21.yaml) | 5 | Jamba2-Mini | 2026-01-06 |
| [Aleph Alpha](aleph_alpha.yaml) | 3 | Bienenelfe-Mini | 2026-11-24 |
| [Alibaba](alibaba.yaml) | 27 | Qwen4-35B-A3B | 2026-12-03 |
| [Amazon](amazon.yaml) | 1 | Ergo | 2026-11-23 |
| [Ant Group](ant_group.yaml) | 17 | Ling-3.3-flash | 2026-12-24 |
| [Arcee](arcee.yaml) | 4 | Trinity-Large | 2026-04-01 |
| [Baidu](baidu.yaml) | 4 | ERNIE-5.5-Flash | 2026-11-23 |
| [BharatGen](bharatgen.yaml) | 4 | Param2-17B-A2.4B | 2026-02-16 |
| [ByteDance](bytedance.yaml) | 3 | Seed-OSS-36B | 2025-08-20 |
| [China Telecom](china_telecom.yaml) | 5 | Xing4.1 | 2026-11-25 |
| [Cohere](cohere.yaml) | 4 | North-Mini-Code-1.0 | 2026-06-05 |
| [DeepSeek](deepseek.yaml) | 7 | DeepSeek-V4.1-Flash | 2026-09-10 |
| [Google](google.yaml) | 13 | gemma-4-12B | 2026-05-23 |
| [Huawei](huawei.yaml) | 6 | openPangu-2.0-Pro | 2026-07-30 |
| [Hugging Face](hugging_face.yaml) | 1 | SmolLM3-3B | 2025-07-08 |
| [IBM](ibm.yaml) | 20 | granite-4.2-8b | 2026-08-07 |
| [iFlytek](iflytek.yaml) | 4 | Spark-X2.6-4B | 2026-10-19 |
| [IFM](ifm.yaml) | 7 | K2-Horizon-MoVA-36B-A4B | 2026-09-01 |
| [JD](jd.yaml) | 1 | JoyAI-LLM-Flash | 2026-02-14 |
| [JetBrains](jetbrains.yaml) | 3 | Mellum2.1-12B-A2.5B | 2026-09-20 |
| [Kakao](kakao.yaml) | 6 | kanana-2-3b | 2026-07-24 |
| [KRAFTON](krafton.yaml) | 2 | Raon-1-mini | 2026-11-24 |
| [LG](lg.yaml) | 8 | K-EXAONE-2.0-750B-A37B | 2026-07-29 |
| [Liquid AI](liquid_ai.yaml) | 13 | LFM3-1.7B | 2026-10-23 |
| [Meituan](meituan.yaml) | 1 | LongCat-2.5 | 2026-11-04 |
| [Meta](meta.yaml) | 5 | Muse-Glimmer-1.5-30B | 2026-12-10 |
| [Microsoft](microsoft.yaml) | 7 | Aion-1.0-Instruct-2.3B | 2026-11-18 |
| [MiniMax](minimax.yaml) | 8 | MiniMax-M3.1-Flash | 2026-10-17 |
| [Mistral](mistral.yaml) | 15 | NemoChonk-Nano-95B-A7B | 2026-12-16 |
| [Moonshot](moonshot.yaml) | 8 | Kimi-K3.1-Pro | 2026-11-02 |
| [Motif](motif.yaml) | 3 | Motif-3 | 2026-08-07 |
| [Nanbeige](nanbeige.yaml) | 5 | Nanbeige4.3-3B | 2026-12-08 |
| [Naver](naver.yaml) | 4 | HyperCLOVAX-SEED-Think-32B | 2025-12-23 |
| [Nex AGI](nex_agi.yaml) | 1 | Nex-N3-266B | 2026-12-06 |
| [NVIDIA](nvidia.yaml) | 11 | Nemotron-Labs-Dory2.0-4B | 2026-12-20 |
| [OpenAI](openai.yaml) | 2 | gpt-oss-20b | 2025-08-04 |
| [OpenBMB](openbmb.yaml) | 7 | MiniCPM5-15B-A2.5B | 2026-11-18 |
| [Poolside](poolside.yaml) | 4 | Laguna-S-2.1 | 2026-07-13 |
| [Preferred Networks](preferred_networks.yaml) | 7 | plamo-3-nict-8b | 2025-10-24 |
| [Recursive](recursive.yaml) | 2 | flint-v1.1 | 2026-12-02 |
| [Reflection](reflection.yaml) | 1 | Beam-1.0-501B-A23B | 2026-10-07 |
| [Sarvam](sarvam.yaml) | 2 | sarvam-30b | 2026-03-03 |
| [Sber](sber.yaml) | 5 | GigaChat4-708B-A41B | 2026-11-20 |
| [Shanghai AI Lab](shanghai_ai_lab.yaml) | 2 | Sage-NCP-Preview-9B | 2026-12-23 |
| [SK Telecom](sk_telecom.yaml) | 4 | A.X-K2 | 2026-07-28 |
| [Soket](soket.yaml) | 1 | EKA-1 | 2026-11-30 |
| [StepFun](stepfun.yaml) | 4 | Step-5 | 2026-09-20 |
| [Swiss AI](swiss_ai.yaml) | 7 | Apertus-v1.5-8B | 2026-07-24 |
| [Tencent](tencent.yaml) | 10 | Hy4.1-flash | 2026-12-22 |
| [Thinking Machines](thinking_machines.yaml) | 4 | Inkling-2-Mini | 2026-11-17 |
| [TII](tii.yaml) | 9 | Falcon-H1-Tiny-90M | 2026-01-12 |
| [Trillion Labs](trillion_labs.yaml) | 7 | Gravity-30B-A5B | 2026-09-09 |
| [Upstage](upstage.yaml) | 2 | Solar-Open2-250B | 2026-07-22 |
| [Xiaohongshu](xiaohongshu.yaml) | 2 | dots3-note | 2026-08-09 |
| [Xiaomi](xiaomi.yaml) | 6 | MiMo-V2.6-Pro | 2026-09-21 |
| [Yandex](yandex.yaml) | 2 | AliceAI-Foundation-80B-A3B | 2026-09-12 |
| [Z.ai](zai.yaml) | 13 | GLM-5.4 | 2026-12-01 |
| [Zyphra](zyphra.yaml) | 2 | ZAYA1-74B | 2026-05-05 |
