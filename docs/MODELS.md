# Models

Published models that were compared with Transformers.

A text goes through the model: three quarters at once, and the rest
one token at a time, while a second sequence joins in the same steps. The tables
show how often the most likely next token is the same as in Transformers with
`F32`, and how far the scores are apart on average. The last column is Transformers
itself in `BF16`, next to its own `F32`.

On an NVIDIA A40, with 795 to 1254 tokens, and 5,171 for Phi-4-mini:

| Model | `F32` | `BF16` | `BF16` in Transformers |
|---|---|---|---|
| Nanbeige4.3-3B | 100%, 0.00004 | 97.7%, 0.156 | 97.7%, 0.171 |
| Aion-1.0-Instruct-2.3B | 100%, 0.00001 | 98.6%, 0.029 | 98.2%, 0.031 |
| olmicro-810m-base | 100%, 0.00001 | 98.6%, 0.044 | 99.0%, 0.050 |
| olmicro-450m-base | 100%, 0.00001 | 98.9%, 0.039 | 98.9%, 0.050 |
| olmicro-275m-base | 100%, 0.00001 | 98.9%, 0.038 | 99.3%, 0.049 |
| olmicro-2.7b-base | 100%, 0.00001 | 98.9%, 0.053 | 98.2%, 0.057 |
| olmicro-1.4b-base | 100%, 0.00001 | 99.3%, 0.046 | 99.0%, 0.051 |
| Spark-X2.6-4B | 100%, 0.00003 | 99.8%, 0.098 | 99.6%, 0.096 |
| Spark-X2.6-1.7B | 100%, 0.00003 | 99.5%, 0.098 | 99.2%, 0.172 |
| K2-Horizon-7B | 100%, 0.00001 | 98.3%, 0.046 | 98.6%, 0.061 |
| K2-Horizon-3.7B | 100%, 0.00001 | 98.1%, 0.053 | 97.8%, 0.120 |
| K2-Horizon-0.9B | 100%, 0.00001 | 97.2%, 0.049 | 97.7%, 0.054 |
| Spark-X2.5-4B | 100%, 0.00003 | 99.4%, 0.246 | 99.3%, 0.098 |
| Spark-X2.5-1.7B | 100%, 0.00003 | 98.9%, 0.087 | 99.0%, 0.093 |
| kanana-2-1.3b-instruct | 100%, 0.00003 | 96.8%, 0.327 | 97.2%, 0.387 |
| Apertus-V1.5-8B-ungated | 100%, 0.00001 | 98.0%, 0.047 | 97.7%, 0.099 |
| Nanbeige4.2-3B | 100%, 0.00004 | 98.1%, 0.158 | 98.2%, 0.155 |
| openPangu-Embedded-1B-V1.1 | 100%, 0.00014 | 94.9%, 0.250 | 95.6%, 0.237 |
| tiny-aya-global | 100%, 0.00001 | 98.2%, 0.026 | 98.4%, 0.032 |
| MiniCPM-SALA | 100%, 0.00001 | 99.1%, 0.034 | 99.0%, 0.035 |
| plamo-3-nict-8b-base, `q8_0` | 100%, 0.00001 | 99.4%, 0.024 | 99.4%, 0.030 |
| MiniCPM4.1-8B | 100%, 0.00001 | 99.2%, 0.034 | 99.4%, 0.042 |
| gemma-3-270m-it | 100%, 0.00003 | 98.7%, 0.199 | 97.7%, 0.255 |
| plamo-2.1-2b-cpt | 100%, 0.00002 | 99.4%, 0.063 | 99.2%, 0.066 |
| gemma-3n-E2B-it | 100%, 0.00002 | 99.0%, 0.150 | 98.7%, 0.178 |
| Motif-2.6B | 100%, 0.00001 | 97.8%, 0.056 | 97.3%, 0.064 |
| MiniCPM4-8B | 100%, 0.00001 | 99.3%, 0.035 | 99.0%, 0.040 |
| MiniCPM4-0.5B | 100%, 0.00001 | 99.6%, 0.033 | 99.4%, 0.036 |
| gemma-3n-E4B-it | 100%, 0.00010 | 99.1%, 0.171 | 99.2%, 0.205 |
| Param-1-2.9B-Instruct, `q8_0` | 100%, 0.00001 | 98.7%, 0.025 | 98.6%, 0.030 |
| MiMo-7B-RL | 100%, 0.00024 | 98.2%, 0.084 | 98.1%, 0.092 |
| Mellum-4b-base | 100%, 0.00000 | 98.3%, 0.023 | 98.5%, 0.024 |
| HyperCLOVAX-SEED-Text-Instruct-1.5B | 100%, 0.00001 | 98.0%, 0.060 | 98.2%, 0.073 |
| gemma-3-1b-it | 100%, 0.00004 | 99.2%, 0.128 | 98.8%, 0.139 |
| gemma-3-4b-it | 100%, 0.00002 | 98.9%, 0.082 | 99.1%, 0.111 |
| plamo-2-1b | 100%, 0.00001 | 98.4%, 0.034 | 98.0%, 0.059 |
| Bienenelfe-Mini | 99.9%, 0.06780 | 95.9%, 0.262 | 95.7%, 0.280 |
| LFM3-1.7B | 99.9%, 0.00002 | 97.9%, 0.042 | 96.5%, 0.077 |
| NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 | 100%, 0.00011 | 99.1%, 0.347 | 98.9%, 0.629 |
| LFM2.5-24B-A2B, FP8 | 100%, 0.00001 | 86.6%, 0.602 | 87.8%, 0.557 |
| MiniCPM5-2B | 100%, 0.00001 | 99.2%, 0.049 | 98.9%, 0.055 |
| Ling-3.0-tiny | 100%, 0.00000 | 97.3%, 0.094 | 97.6%, 0.091 |
| granite-4.2-8b | 100%, 0.00004 | 98.3%, 0.178 | 98.6%, 0.206 |
| granite-4.2-3b | 100%, 0.00004 | 98.6%, 0.172 | 98.1%, 0.198 |
| granite-4.2-30b, FP8 | 100%, 0.00005 | 98.1%, 0.223 | 97.7%, 0.230 |
| LFM2.5-2.6B | 100%, 0.00001 | 99.3%, 0.045 | 98.5%, 0.055 |
| kanana-2-3b-instruct | 100%, 0.00005 | 98.0%, 0.191 | 97.2%, 0.258 |
| granite-swash-3b-a600m | 100%, 0.00001 | 96.2%, 0.141 | 97.0%, 0.119 |
| granite-swash-2b | 100%, 0.00001 | 98.4%, 0.034 | 98.2%, 0.040 |
| LFM2.5-230M | 100%, 0.00000 | 98.8%, 0.029 | 98.8%, 0.037 |
| LFM2.5-8B-A1B | 100%, 0.00001 | 86.0%, 0.639 | 92.2%, 0.357 |
| MiniCPM5-1B | 100%, 0.00001 | 98.4%, 0.048 | 98.8%, 0.053 |
| ZAYA1-8B | 99.6%, 0.21951 | 97.4%, 0.386 | 94.3%, 1.361 |
| Apertus-v1.1-1.5B-Instruct | 100%, 0.00001 | 97.5%, 0.053 | 97.2%, 0.101 |
| Apertus-v1.1-0.5B-Instruct | 100%, 0.00002 | 97.3%, 0.069 | 96.5%, 0.124 |
| Apertus-v1.1-4B-Instruct | 100%, 0.00001 | 98.3%, 0.051 | 98.5%, 0.105 |
| granite-4.1-8b | 100%, 0.00001 | 98.8%, 0.065 | 98.9%, 0.070 |
| granite-4.1-3b | 100%, 0.00002 | 98.2%, 0.098 | 98.7%, 0.089 |
| granite-4.1-30b, FP8 | 100%, 0.00002 | 99.0%, 0.104 | 98.6%, 0.092 |
| LFM2.5-350M | 100%, 0.00001 | 97.7%, 0.060 | 97.4%, 0.079 |
| GigaChat3.1-10B-A1.8B | 99.9%, 0.02001 | 97.2%, 0.194 | 97.5%, 0.195 |
| GigaChat3.1-10B-A1.8B, FP8 | 100%, 0.02841 | 97.9%, 0.181 | 97.2%, 0.198 |
| AI21-Jamba2-3B | 100%, 0.00001 | 99.3%, 0.044 | 98.9%, 0.050 |
| Youtu-LLM-2B | 100%, 0.00003 | 97.7%, 0.194 | 97.1%, 0.191 |
| Trinity-Nano-Preview | 100%, 0.00007 | 96.5%, 0.178 | 96.2%, 0.218 |
| AI21-Jamba-Reasoning-3B | 100%, 0.00001 | 99.3%, 0.046 | 99.1%, 0.053 |
| Apertus-8B-Instruct-2509 | 100%, 0.00002 | 97.7%, 0.066 | 97.3%, 0.188 |
| Hunyuan-0.5B-Instruct | 100%, 0.00001 | 96.0%, 0.047 | 94.9%, 0.075 |
| Hunyuan-1.8B-Instruct | 100%, 0.00001 | 97.4%, 0.054 | 96.6%, 0.081 |
| Hunyuan-4B-Instruct | 100%, 0.00001 | 98.0%, 0.046 | 98.2%, 0.052 |
| Hunyuan-7B-Instruct | 100%, 0.00001 | 98.5%, 0.032 | 98.7%, 0.056 |
| AFM-4.5B | 100%, 0.00001 | 98.8%, 0.063 | 98.5%, 0.056 |
| EXAONE-4.0-1.2B | 100%, 0.00002 | 97.2%, 0.120 | 95.9%, 0.197 |
| SmolLM3-3B | 100%, 0.00001 | 98.3%, 0.068 | 98.6%, 0.079 |
| ERNIE-4.5-0.3B-PT | 100%, 0.00001 | 97.9%, 0.053 | 97.7%, 0.060 |
| Phi-tiny-MoE-instruct | 99.9%, 0.00004 | 94.5%, 0.655 | 94.6%, 0.745 |
| Phi-mini-MoE-instruct | 100%, 0.00005 | 94.3%, 1.051 | 94.5%, 1.055 |
| kanana-1.5-2.1b-instruct-2505 | 100%, 0.00002 | 98.0%, 0.119 | 98.5%, 0.119 |
| HyperCLOVAX-SEED-Text-Instruct-0.5B | 100%, 0.00001 | 97.2%, 0.092 | 97.4%, 0.100 |
| Falcon-E-1B-Instruct | 97.5%, 0.11958 | 97.1%, 0.127 | 97.7%, 0.127 |
| Falcon-E-3B-Instruct | 97.2%, 0.13339 | 97.0%, 0.137 | 98.1%, 0.138 |
| bitnet-b1.58-2B-4T | 97.3%, 0.15397 | 96.4%, 0.175 | 96.6%, 0.171 |
| GLM-4-9B-0414 | 100%, 0.00001 | 98.8%, 0.038 | 97.7%, 0.097 |
| EXAONE-Deep-2.4B | 100%, 0.00001 | 99.2%, 0.035 | 98.9%, 0.044 |
| EXAONE-Deep-7.8B | 100%, 0.00013 | 94.8%, 0.346 | 94.4%, 0.613 |
| Phi-4-mini-instruct | 100%, 0.00004 | 96.1%, 0.061 | 96.4%, 0.074 |
| NVIDIA-Nemotron-3-Nano-4B | 100%, 0.00001 | 98.9%, 0.029 | 99.3%, 0.028 |
| gemma-4-E4B-it | 100%, 0.00004 | 98.5%, 0.193 | 98.1%, 0.230 |
| gemma-4-E2B-it | 100%, 0.00009 | 96.8%, 1.066 | 97.4%, 0.390 |
| Qwen3.5-35B-A3B, FP8 | 100%, 0.00001 | 98.2%, 0.207 | 98.2%, 0.185 |
| Qwen3.5-27B, FP8 | 100%, 0.00003 | 99.3%, 0.119 | 99.0%, 0.132 |
| Olmo-Hybrid-Instruct-SFT-7B | 100%, 0.00001 | 99.7%, 0.055 | 99.9%, 0.057 |
| Nanbeige4.1-3B | 100%, 0.00006 | 98.7%, 0.140 | 97.8%, 0.215 |
| Falcon-H1-Tiny-90M-Instruct | 100%, 0.00002 | 98.9%, 0.120 | 99.2%, 0.133 |
| LFM2.5-1.2B-Instruct | 100%, 0.00001 | 98.5%, 0.035 | 98.2%, 0.040 |
| NVIDIA-Nemotron-3-Nano-30B-A3B, FP8 | 100%, 0.00621 | 98.5%, 0.170 | 98.5%, 0.170 |
| Devstral-Small-2-24B-Instruct-2512, FP8 | 100%, 0.00001 | 99.5%, 0.036 | 99.2%, 0.041 |
| Nanbeige4-3B-Thinking-2511 | 100%, 0.00009 | 97.3%, 0.322 | 97.2%, 0.324 |
| Olmo-3-7B-Instruct | 100%, 0.00001 | 98.1%, 0.040 | 99.0%, 0.048 |
| Ministral-3-8B-Instruct-2512 | 100%, 0.00001 | 98.9%, 0.027 | 99.3%, 0.050 |
| Ministral-3-3B-Instruct-2512 | 100%, 0.00001 | 98.9%, 0.029 | 98.8%, 0.043 |
| Ministral-3-14B-Instruct-2512, FP8 | 100%, 0.00002 | 99.8%, 0.045 | 99.8%, 0.041 |
| granite-4.0-h-350m | 100%, 0.00002 | 98.2%, 0.155 | 98.5%, 0.158 |
| granite-4.0-h-1b | 100%, 0.00002 | 97.9%, 0.088 | 98.2%, 0.089 |
| granite-4.0-350m | 100%, 0.00001 | 97.7%, 0.056 | 97.9%, 0.060 |
| granite-4.0-1b | 100%, 0.00001 | 99.5%, 0.061 | 99.0%, 0.062 |
| LFM2-8B-A1B | 100%, 0.00000 | 93.1%, 0.295 | 92.3%, 0.347 |
| LFM2-2.6B | 100%, 0.00001 | 98.4%, 0.038 | 97.9%, 0.045 |
| granite-4.0-micro | 100%, 0.00001 | 99.2%, 0.064 | 98.6%, 0.065 |
| granite-4.0-h-tiny | 100%, 0.00001 | 98.3%, 0.122 | 97.9%, 0.113 |
| granite-4.0-h-small, FP8 | 100%, 0.00001 | 98.8%, 0.114 | 98.6%, 0.114 |
| granite-4.0-h-micro | 100%, 0.00001 | 98.7%, 0.060 | 97.9%, 0.061 |
| NVIDIA-Nemotron-Nano-9B-v2 | 100%, 0.00001 | 99.1%, 0.029 | 98.9%, 0.027 |
| Qwen3-Coder-30B-A3B-Instruct, FP8 | 100%, 0.00001 | 99.1%, 0.333 | 98.9%, 0.330 |
| Tri-7B | 100%, 0.00001 | 98.9%, 0.040 | 98.9%, 0.072 |
| A.X-3.1-Light | 100%, 0.00001 | 99.6%, 0.024 | 99.4%, 0.028 |
| LFM2-700M | 100%, 0.00001 | 99.0%, 0.031 | 98.8%, 0.041 |
| LFM2-350M | 100%, 0.00001 | 99.1%, 0.038 | 99.0%, 0.049 |
| LFM2-1.2B | 100%, 0.00001 | 98.4%, 0.031 | 98.3%, 0.042 |
| kanana-1.5-8b-instruct-2505 | 100%, 0.00006 | 99.0%, 0.135 | 99.0%, 0.171 |
| Falcon-H1-7B-Instruct | 100%, 0.00003 | 98.6%, 0.121 | 98.6%, 0.138 |
| Falcon-H1-3B-Instruct | 100%, 0.00002 | 99.4%, 0.081 | 99.4%, 0.088 |
| Falcon-H1-1.5B-Instruct | 100%, 0.00003 | 99.0%, 0.114 | 99.1%, 0.119 |
| Falcon-H1-1.5B-Deep-Instruct | 100%, 0.00002 | 99.3%, 0.131 | 98.8%, 0.146 |
| Falcon-H1-0.5B-Instruct | 100%, 0.00002 | 98.9%, 0.118 | 98.9%, 0.134 |
| OLMo-2-0425-1B-Instruct | 100%, 0.00001 | 99.1%, 0.045 | 99.0%, 0.053 |
| Qwen3-30B-A3B, FP8 | 100%, 0.00309 | 98.3%, 0.366 | 98.7%, 0.377 |
| Qwen3-32B, FP8 | 100%, 0.00002 | 99.7%, 0.133 | 99.7%, 0.131 |
| Seed-Coder-8B-Instruct | 100%, 0.00001 | 99.4%, 0.033 | 99.4%, 0.032 |
| granite-3.3-8b-instruct | 100%, 0.00001 | 99.0%, 0.035 | 99.1%, 0.040 |
| granite-3.3-2b-instruct | 100%, 0.00001 | 98.4%, 0.038 | 98.5%, 0.043 |
| academic-ds-9B | 100%, 0.00925 | 97.9%, 0.136 | 97.7%, 0.131 |
| Tri-1.9B-Base | 100%, 0.00000 | 99.2%, 0.028 | 99.2%, 0.031 |
| Tri-0.5B-Base | 100%, 0.00000 | 99.4%, 0.033 | 99.3%, 0.036 |
| YandexGPT-5-Lite-8B-instruct | 100%, 0.00001 | 98.5%, 0.136 | 98.5%, 0.141 |
| granite-3.2-8b-instruct | 100%, 0.00001 | 98.7%, 0.071 | 98.8%, 0.068 |
| granite-3.2-2b-instruct | 100%, 0.00001 | 99.3%, 0.054 | 98.8%, 0.072 |
| OLMoE-1B-7B-0125-Instruct | 100%, 0.00288 | 98.1%, 0.119 | 98.0%, 0.135 |
| internlm3-8b-instruct | 100%, 0.00001 | 98.4%, 0.030 | 98.2%, 0.032 |

On an NVIDIA RTX A6000, with 795 or 874 tokens:

| Model | `F32` | `BF16` | `BF16` in Transformers |
|---|---|---|---|
| Qwen3.8-27B, FP8 | 100%, 0.00004 | 99.2%, 0.094 | 99.0%, 0.089 |
| Qwen3.6-27B, FP8 | 100%, 0.00005 | 99.2%, 0.183 | 99.0%, 0.165 |
| Qwen3.5-9B | 100%, 0.00001 | 99.5%, 0.039 | 99.7%, 0.050 |
| Qwen3.5-4B | 100%, 0.00001 | 99.3%, 0.046 | 99.1%, 0.044 |
| Qwen3.5-2B | 100%, 0.00001 | 99.5%, 0.028 | 99.2%, 0.030 |
| Qwen3.5-0.8B | 100%, 0.00000 | 99.0%, 0.032 | 98.9%, 0.036 |
| Qwen3.6-35B-A3B, FP8 | 100%, 0.00001 | 97.9%, 0.235 | 98.3%, 0.224 |
| Qwen3-14B, FP8 | 100%, 0.00002 | 99.2%, 0.063 | 99.2%, 0.100 |
| Qwen3-8B | 100%, 0.00006 | 99.2%, 0.154 | 99.2%, 0.110 |
| Qwen3-4B | 100%, 0.00002 | 98.7%, 0.090 | 98.5%, 0.106 |
| Qwen3-1.7B | 100%, 0.00002 | 98.4%, 0.074 | 98.4%, 0.111 |
| Qwen2.5-1.5B-Instruct | 100%, 0.00001 | 98.7%, 0.062 | 95.3%, 0.433 |

On an NVIDIA L40S, with about 355 tokens:

| Model | `F32` | `BF16` | `BF16` in Transformers |
|---|---|---|---|
| gpt-oss-20b, MXFP4 | 100%, 0.00000 | 96.4%, 0.111 | 96.6%, 0.130 |
| DeepSeek-R1-Distill-Llama-8B | 100%, 0.00001 | 98.9%, 0.033 | 98.6%, 0.036 |
| SmolLM2-1.7B-Instruct | 100%, 0.00001 | 97.6%, 0.159 | 97.2%, 0.166 |
| Qwen3-0.6B | 100%, 0.00001 | 96.2%, 0.047 | 95.5 to 97.2%, 0.062 |

**Only the first layers** of these models were compared in `F32` so far, on the A40. The whole
models need a larger GPU. In `BF16`, all layers of fourteen of them fit:

| Model | `BF16` | `BF16` in Transformers |
|---|---|---|
| Gravity-16B-A3B-Base | 96.7%, 0.107 | 97.0%, 0.118 |
| Motif-2-12.7B-Instruct | 98.8%, 0.059 | 99.0%, 0.058 |
| Ring-mini-linear-2.0 | 91.4%, 0.486 | 92.6%, 0.496 |
| gemma-3-12b-it | 98.9%, 0.077 | 98.8%, 0.092 |
| MiniCPM5-15B-A2.5B | 97.7%, 0.116 | 97.3%, 0.144 |
| Mellum2.1-12B-A2.5B-Thinking | 97.7%, 1.018 | 98.2%, 1.183 |
| gemma-4-12B-it | 85.1%, 1.974 | 88.5%, 1.305 |
| Ling-mini-2.0 | 97.6%, 0.179 | 97.1%, 0.227 |
| kanana-1.5-15.7b-a3b-instruct | 96.4%, 0.290 | 96.4%, 0.282 |
| HyperCLOVAX-SEED-Think-14B | 97.3%, 0.067 | 96.6%, 0.082 |
| Ling-lite-1.5 | 97.2%, 0.210 | 97.0%, 0.185 |
| Phi-4-reasoning | 99.0%, 0.026 | 99.1%, 0.030 |
| Ling-lite | 97.8%, 0.192 | 98.0%, 0.180 |
| Moonlight-16B-A3B-Instruct | 98.6%, 0.093 | 98.3%, 0.103 |

The first layers of each model:

| Model | `model_type` | Layers | `F32` | `BF16` | `BF16` in Transformers |
|---|---|---|---|---|---|
| [Gravity-16B-A3B-Base](https://huggingface.co/trillionlabs/Gravity-16B-A3B-Base/tree/7b083f1032d524a4703d485741542b2dc2df9963) | `gravity_moe` | 10 | 100%, 0.00000 | 92.4%, 0.076 | 93.2%, 0.085 |
| [Param2-17B-A2.4B-Thinking, `q8_0`](https://huggingface.co/arunmcops/Param2-17B-A2.4B-Thinking-GGUF/blob/2245b8460a7956d2153815b7495880a804c1ae5a/Param2-17B-A2.4B-Thinking-Q8_0.gguf) | `param2moe` | 7 | 100%, 0.00001 | 96.8%, 0.080 | 95.2%, 0.108 |
| [Motif-2-12.7B-Instruct](https://huggingface.co/Motif-Technologies/Motif-2-12.7B-Instruct/tree/110289b97f7e85311262608a0e454cdc5faf20fa) | `Motif` | 20 | 100%, 0.00001 | 95.4%, 0.037 | 95.7%, 0.044 |
| [Ring-mini-linear-2.0](https://huggingface.co/inclusionAI/Ring-mini-linear-2.0/tree/01e368418a49a712bc1558ff302f0e97a714c0f5) | `bailing_moe_linear` | 10 | 100%, 0.00001 | 87.7%, 0.331 | 86.9%, 0.342 |
| [gemma-3-12b-it](https://huggingface.co/unsloth/gemma-3-12b-it/tree/9478e665381f42974aa06177b019352fb6291876) | `gemma3` | 20 | 100%, 0.00000 | 98.2%, 0.010 | 97.6%, 0.012 |
| [NVIDIA-Nemotron-3.5-Lightning-30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9) | `nemotron_h` | 12 | 100%, 0.00001 | 95.0%, 0.086 | 95.1%, 0.081 |
| [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/tree/060a32668a2363f99451509bac436c103e7c5268) | `minicpm5_moe` | 14 | 100%, 0.00001 | 95.4%, 0.117 | 94.4%, 0.125 |
| [Mellum2.1-12B-A2.5B-Thinking](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking/tree/92ddae9fc7665e9f801d141d2e5a6b2caf2460c4) | `mellum` | 21 | 100%, 0.00002 | 90.0%, 0.334 | 90.1%, 0.320 |
| [gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d) | `gemma4_unified` | 18 | 100%, 0.00005 | 96.8%, 0.230 | 27.7%, 0.287 |
| [gemma-4-31B-it](https://huggingface.co/google/gemma-4-31B-it/tree/842da3794eaa0b77d5f08bae87a17459d91ff475) | `gemma4` | 12 | 100%, 0.00002 | 98.2%, 0.140 | 16.9%, 0.152 |
| [gemma-4-26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) | `gemma4` | 6 | 100%, 0.00006 | 97.3%, 0.693 | 5.7%, 0.769 |
| [NVIDIA-Nemotron-3-Super-120B-A12B, FP8](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8/tree/744b1880a37996c5d56bf454ae164dfd74d77c4e) | `nemotron_h` | 10 | 100%, 0.00000 | 97.3%, 0.022 | 98.0%, 0.020 |
| [kanana-2-30b-a3b-instruct-2601](https://huggingface.co/kakaocorp/kanana-2-30b-a3b-instruct-2601/tree/4a781fe5027da4af8d8208cb21bc5108b913bb62) | `deepseek_v3` | 12 | 100%, 0.00001 | 93.5%, 0.088 | 91.2%, 0.100 |
| [Olmo-3.1-32B-Instruct](https://huggingface.co/allenai/Olmo-3.1-32B-Instruct/tree/ac0587e4a7744a551c059d8cd17ba220bc940dae) | `olmo3` | 10 | 100%, 0.00000 | 97.4%, 0.015 | 97.4%, 0.017 |
| [Magistral-Small-2509](https://huggingface.co/mistralai/Magistral-Small-2509/tree/a31cc96ab10cf19bc42c628fedf1e359e0853c49) | `mistral` | 10 | 100%, 0.00000 | 96.7%, 0.011 | 96.0%, 0.013 |
| [Qwen3-Next-80B-A3B-Instruct, FP8](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct-FP8/tree/c5f5f263bdd5cc134092897864e8905d8fe7b928) | `qwen3_next` | 8 | 100%, 0.00000 | 95.2%, 0.039 | 96.4%, 0.034 |
| [DeepSeek-V3.1, FP8](https://huggingface.co/deepseek-ai/DeepSeek-V3.1/tree/c0781d039fb7a1ba2abc4add0bdc293e92d2b8db) | `deepseek_v3` | 4 | 100%, 0.00000 | 98.5%, 0.016 | 98.3%, 0.019 |
| [Ling-mini-2.0](https://huggingface.co/inclusionAI/Ling-mini-2.0/tree/a810f6416bc4e1e29c9d7f271dd2fa7e56e71eab) | `bailing_moe` | 11 | 100%, 0.00001 | 94.3%, 0.217 | 91.9%, 0.258 |
| [kanana-1.5-15.7b-a3b-instruct](https://huggingface.co/kakaocorp/kanana-1.5-15.7b-a3b-instruct/tree/df9d415c38e198149a65957cb4dec6cf2a7ba162) | `mixtral` | 16 | 100%, 0.00001 | 87.7%, 0.153 | 88.0%, 0.148 |
| [HyperCLOVAX-SEED-Think-14B](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-14B/tree/9b74e35d4c7e4ffec489f4171273caca8948a2b9) | `hyperclovax` | 20 | 100%, 0.00001 | 96.8%, 0.018 | 96.4%, 0.022 |
| [Mistral-Small-3.2-24B-Instruct-2506](https://huggingface.co/mistralai/Mistral-Small-3.2-24B-Instruct-2506/tree/95a6d26c4bfb886c58daf9d3f7332c857cb27b43) | `mistral` | 10 | 100%, 0.00000 | 97.4%, 0.012 | 97.1%, 0.014 |
| [FlexOlmo-7x7B-1T](https://huggingface.co/allenai/FlexOlmo-7x7B-1T/tree/0dabfa2e5fd7d8c4bec7e3d3b1a05608255fb096) | `flex_olmo` | 3 | 100%, 0.00000 | 98.4%, 0.016 | 97.7%, 0.019 |
| [Falcon-H1-34B-Instruct](https://huggingface.co/tiiuae/Falcon-H1-34B-Instruct/tree/6e6890e26cba1f58b1e6ee70d654ddf054f9fce8) | `falcon_h1` | 12 | 100%, 0.00000 | 96.0%, 0.022 | 95.9%, 0.023 |
| [Ling-lite-1.5](https://huggingface.co/inclusionAI/Ling-lite-1.5/tree/ef1ac33ce4c3dca4bc01873b2030e6a264c5ef99) | `bailing_moe` | 15 | 100%, 0.00001 | 90.7%, 0.184 | 91.5%, 0.158 |
| [Phi-4-reasoning](https://huggingface.co/microsoft/Phi-4-reasoning/tree/1de18ec97600877ce63dbf60c73b998da99f0195) | `phi3` | 20 | 100%, 0.00002 | 97.7%, 0.033 | 97.5%, 0.038 |
| [Mistral-Small-3.1-24B-Instruct-2503](https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/tree/6422280d08bb8453a133c022ef110d6fdef41559) | `mistral` | 10 | 100%, 0.00000 | 96.7%, 0.012 | 96.5%, 0.014 |
| [QwQ-32B](https://huggingface.co/Qwen/QwQ-32B/tree/976055f8c83f394f35dbd3ab09a285a984907bd0) | `qwen2` | 8 | 100%, 0.00001 | 98.5%, 0.017 | 97.4%, 0.029 |
| [Mistral-Small-24B-Instruct-2501](https://huggingface.co/mistralai/Mistral-Small-24B-Instruct-2501/tree/8f4e4ef338fcc155464a42e15580e27a3bc91dd9) | `mistral` | 10 | 100%, 0.00000 | 96.5%, 0.010 | 97.0%, 0.013 |
| [Ling-lite](https://huggingface.co/inclusionAI/Ling-lite/tree/d80333a0f637caa11a37629af46e0c0cf387de45) | `bailing_moe` | 15 | 100%, 0.00001 | 89.4%, 0.192 | 89.5%, 0.175 |
| [Moonlight-16B-A3B-Instruct](https://huggingface.co/moonshotai/Moonlight-16B-A3B-Instruct/tree/4e735b07a89f73647dfab71ab91b840f362ede5b) | `deepseek_v3` | 15 | 100%, 0.00001 | 95.3%, 0.092 | 94.3%, 0.110 |

Four of them were also cut later, and the other layers compared as a small model of their own.
In `F32`, the last layers of each one match as well: 20 to 38 of HyperCLOVAX-SEED-Think-14B (100%,
0.00003), 33 to 48 of gemma-4-12B-it (100%, 0.00002), 16 to 32 of kanana-1.5-15.7b-a3b-instruct
(100%, 0.00987) and 14 to 28 of the larger MiniCPM5 (100%, 0.00302).

`BF16` rounds more than `F32`, so it cannot match exactly, here or in
Transformers. The two are about equally close. The range for Qwen3-0.6B comes from
two versions of attention that Transformers has.

**In `BF16`, the error of a few models depends on the length of the prompt.** Here is the
error at 31 to 33 lengths of the same text. The kernels are fast in one row, and the
portable ones of `nn` in the next. Transformers uses its `eager` attention:

| Model | Kernels | Middle | Largest | Above 0.7 |
|---|---|---|---|---|
| Gemma 4 E2B | fast | 0.386 | 2.267 | 10 of 33 |
| | portable | 0.323 | 0.412 | 0 of 33 |
| | Transformers | 0.446 | 1.730 | 7 of 33 |
| LFM2.5-8B-A1B | fast | 0.653 | 1.377 | 7 of 31 |
| | portable | 0.275 | 0.400 | 0 of 31 |
| | Transformers | 0.579 | 1.826 | 6 of 31 |

So one number in the tables above can be high or low by chance.

**Gemma 4 has no score above 30.** With only the first layers of a larger one, thousands
of tokens can share that score in `BF16`. The best token says little there, but the error does.

**These have no code in Transformers:** Aion, K2 Horizon, Kanana 2 1.3B, MiMo, MiniCPM4, MiniCPM-SALA,
Motif, Nanbeige 4, OLMicro, openPangu, PLaMo, Ring Mini Linear and Spark. For them,
[`others.py`](../tests/others.py) has the layers in plain PyTorch, written after the code next to
each model. "Transformers" in the tables is this code.

**MiniCPM-SALA looks at more than OpenBMB's version** in texts with more than 8,192 tokens. There,
some layers only look at a few blocks of earlier positions, to be faster. Here they always look at all.

**Three models were compared without their original,** because nobody has an open copy of it: Param 1,
Param 2 and PLaMo 3. Their `q8_0` file was unpacked for Transformers, and both read those weights.

**A few models with experts** have an error above 0.001 in `F32`, because of a close
choice. Two experts can have nearly the same score, and then rounding decides which one
is used. All scores before that token are the same to 0.0002 or better, and later ones
can depend on it:

| Model | Token | How close it was |
|---|---|---|
| Nemotron-3-Nano-30B-A3B, FP8 | 551 | 0.000004 |
| Qwen3-30B-A3B, FP8 | 437 | 0.00000003 |
| OLMoE-1B-7B-0125 | 677 | 0.000000006 |
| GigaChat3.1-10B-A1.8B, FP8 | 250 | exactly the same |
| GigaChat3.1-10B-A1.8B | 694 | exactly the same |
| academic-ds-9B | 781 | 0.0000007, between two groups of experts |

**ZAYA1-8B and Bienenelfe-Mini were also compared in 64 bits** (`reference.py exact`). There, our
`F32` agrees on every token, with an error of 0.00003 and 0.00000. The difference in the table above
comes from Transformers, whose own `F32` chooses other experts at a few tokens.

**BitNet and Falcon-E round the input of each layer** to 8 bits. A tiny difference then becomes a
whole step, so two correct programs do not agree better than this. In `F32`, Transformers was
compared with itself, with `eager` and with `sdpa` attention:

| Model | `llm` | Transformers with `sdpa` |
|---|---|---|
| Falcon-E-1B-Instruct | 97.5%, 0.120 | 97.8%, 0.117 |
| Falcon-E-3B-Instruct | 97.2%, 0.133 | 97.8%, 0.133 |
| bitnet-b1.58-2B-4T | 97.3%, 0.154 | 97.0%, 0.151 |

In LFM3-1.7B, the two best tokens are once only 0.00001 apart, and the order changes.

**LFM3-1.7B is not compared with plain Transformers.** Version 5.27 turns the whole of
each key with its position. In Liquid AI's own code, `partial_rotary_factor` counts, and
only the first half turns. On 15 texts with 48,921 tokens, the model predicts better that
way: the loss is lower by 0.085 on average. So `reference.py` changes this setting.

**Phi-4-mini has two sets of position factors,** for texts up to 4,096 tokens and for longer ones.
Transformers changes from one to the other. `llm` always uses those for long texts, as vLLM does,
because the cache cannot change with them. So the comparison has a text of more than 4,096 tokens.
A text of 494 tokens is predicted as well with either set: the loss is 1.684 with the long one, and
1.690 with the short one.

FP8 and MXFP4 weights stay that small on the GPU in both types. The type is what
the model calculates in.

## Which files

These exact versions were tested. Where the publisher's page needs a login, it is an open copy with the
same weights:

| Model | `model_type` | Version |
|---|---|---|
| [Nanbeige/Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) | `nanbeige` | [`1839e48`](https://huggingface.co/Nanbeige/Nanbeige4.3-3B/tree/1839e48bbb22c1991b1b7ff53122a26d981fc82d) |
| [microsoft/Aion-1.0-Instruct-2.3B](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B) | `aion_instruct` | [`f0323e1`](https://huggingface.co/microsoft/Aion-1.0-Instruct-2.3B/tree/f0323e118c5b811e53e48601a887d40d00e4acf9) |
| [allenai/olmicro-810m-base](https://huggingface.co/allenai/olmicro-810m-base) | `olmicro` | [`20b0f7e`](https://huggingface.co/allenai/olmicro-810m-base/tree/20b0f7e2f60945e1c301a59587f093e934395854) |
| [allenai/olmicro-450m-base](https://huggingface.co/allenai/olmicro-450m-base) | `olmicro` | [`24b0186`](https://huggingface.co/allenai/olmicro-450m-base/tree/24b0186980af347b9bad0ffc5b43363fef50892b) |
| [allenai/olmicro-275m-base](https://huggingface.co/allenai/olmicro-275m-base) | `olmicro` | [`04437a6`](https://huggingface.co/allenai/olmicro-275m-base/tree/04437a6ce781aa9fbd3063f74d372cf7e1999c06) |
| [allenai/olmicro-2.7b-base](https://huggingface.co/allenai/olmicro-2.7b-base) | `olmicro` | [`7a7826f`](https://huggingface.co/allenai/olmicro-2.7b-base/tree/7a7826f1f95306b8e8f11da69a4ae6905dceab89) |
| [allenai/olmicro-1.4b-base](https://huggingface.co/allenai/olmicro-1.4b-base) | `olmicro` | [`fa0993b`](https://huggingface.co/allenai/olmicro-1.4b-base/tree/fa0993b51e6b1d0152332f4988edb7ddf9c66aeb) |
| [XHToken/Spark-X2.6-4B](https://huggingface.co/XHToken/Spark-X2.6-4B) | `spark2_5` | [`12ccdad`](https://huggingface.co/XHToken/Spark-X2.6-4B/tree/12ccdad6047e5a42fc84915b73ec854b50b6cba5) |
| [XHToken/Spark-X2.6-1.7B](https://huggingface.co/XHToken/Spark-X2.6-1.7B) | `spark2_5` | [`6850268`](https://huggingface.co/XHToken/Spark-X2.6-1.7B/tree/68502687140ab16c523253f667bc9c74265da7e0) |
| [IFM/K2-Horizon-7B](https://huggingface.co/IFM/K2-Horizon-7B) | `k2_horizon` | [`5f69be4`](https://huggingface.co/IFM/K2-Horizon-7B/tree/5f69be4e0de6f98024536b997f19ec19b547d852) |
| [IFM/K2-Horizon-3.7B](https://huggingface.co/IFM/K2-Horizon-3.7B) | `k2_horizon` | [`be17816`](https://huggingface.co/IFM/K2-Horizon-3.7B/tree/be17816c7c029f94a87ffd45602019cc1dfc750c) |
| [IFM/K2-Horizon-0.9B](https://huggingface.co/IFM/K2-Horizon-0.9B) | `k2_horizon` | [`d667db3`](https://huggingface.co/IFM/K2-Horizon-0.9B/tree/d667db32e733f611f7451679bda97bbd1baa710f) |
| [XHToken/Spark-X2.5-4B](https://huggingface.co/XHToken/Spark-X2.5-4B) | `spark2_5` | [`607bb1f`](https://huggingface.co/XHToken/Spark-X2.5-4B/tree/607bb1f124c3fa3377fdb01a636ef1b76acf7e00) |
| [XHToken/Spark-X2.5-1.7B](https://huggingface.co/XHToken/Spark-X2.5-1.7B) | `spark2_5` | [`7552f08`](https://huggingface.co/XHToken/Spark-X2.5-1.7B/tree/7552f08b85980cb9fe68c29213554293cb79bc07) |
| [kakaocorp/kanana-2-1.3b-instruct](https://huggingface.co/kakaocorp/kanana-2-1.3b-instruct) | `kanana2_tiny` | [`bf4786a`](https://huggingface.co/kakaocorp/kanana-2-1.3b-instruct/tree/bf4786aa2a1908adce942d53976270132732f720) |
| [cpral/Apertus-V1.5-8B-ungated](https://huggingface.co/cpral/Apertus-V1.5-8B-ungated) | `apertus1p5` | [`edf1139`](https://huggingface.co/cpral/Apertus-V1.5-8B-ungated/tree/edf1139d1f62a4884604c1333f88e119544bf61a) |
| [Nanbeige/Nanbeige4.2-3B](https://huggingface.co/Nanbeige/Nanbeige4.2-3B) | `nanbeige` | [`b82e54b`](https://huggingface.co/Nanbeige/Nanbeige4.2-3B/tree/b82e54bd609793562a75cbf9337970a93369eab5) |
| [trillionlabs/Gravity-16B-A3B-Base](https://huggingface.co/trillionlabs/Gravity-16B-A3B-Base) | `gravity_moe` | [`7b083f1`](https://huggingface.co/trillionlabs/Gravity-16B-A3B-Base/tree/7b083f1032d524a4703d485741542b2dc2df9963) |
| [openpangu/openPangu-Embedded-1B-V1.1](https://huggingface.co/openpangu/openPangu-Embedded-1B-V1.1) | `PanguEmbedded` | [`1530318`](https://huggingface.co/openpangu/openPangu-Embedded-1B-V1.1/tree/15303183d77bc735f5f5cceb317d4d904d716cad) |
| [arunmcops/Param2-17B-A2.4B-Thinking-GGUF](https://huggingface.co/arunmcops/Param2-17B-A2.4B-Thinking-GGUF) | `param2moe` | [`2245b84`](https://huggingface.co/arunmcops/Param2-17B-A2.4B-Thinking-GGUF/blob/2245b8460a7956d2153815b7495880a804c1ae5a/Param2-17B-A2.4B-Thinking-Q8_0.gguf) |
| [1-800-LLMs/tiny-aya-global](https://huggingface.co/1-800-LLMs/tiny-aya-global) | `cohere2` | [`6ca9515`](https://huggingface.co/1-800-LLMs/tiny-aya-global/tree/6ca951521be5148dec4e679f7cab4aca5362c523) |
| [openbmb/MiniCPM-SALA](https://huggingface.co/openbmb/MiniCPM-SALA) | `minicpm_sala` | [`9180fe1`](https://huggingface.co/openbmb/MiniCPM-SALA/tree/9180fe1db74f71fb81bc7105efe88f6b19c959b0) |
| [Motif-Technologies/Motif-2-12.7B-Instruct](https://huggingface.co/Motif-Technologies/Motif-2-12.7B-Instruct) | `Motif` | [`110289b`](https://huggingface.co/Motif-Technologies/Motif-2-12.7B-Instruct/tree/110289b97f7e85311262608a0e454cdc5faf20fa) |
| [mmnga-o/plamo-3-nict-8b-base-gguf](https://huggingface.co/mmnga-o/plamo-3-nict-8b-base-gguf) | `plamo3` | [`e4b163b`](https://huggingface.co/mmnga-o/plamo-3-nict-8b-base-gguf/blob/e4b163b3a62041244c1e27f842a665fcafece191/plamo-3-nict-8b-base-Q8_0.gguf) |
| [inclusionAI/Ring-mini-linear-2.0](https://huggingface.co/inclusionAI/Ring-mini-linear-2.0) | `bailing_moe_linear` | [`01e3684`](https://huggingface.co/inclusionAI/Ring-mini-linear-2.0/tree/01e368418a49a712bc1558ff302f0e97a714c0f5) |
| [openbmb/MiniCPM4.1-8B](https://huggingface.co/openbmb/MiniCPM4.1-8B) | `minicpm` | [`3a8dfed`](https://huggingface.co/openbmb/MiniCPM4.1-8B/tree/3a8dfed9c79a45e07dbff95bcd49d792343fa1a3) |
| [unsloth/gemma-3-270m-it](https://huggingface.co/unsloth/gemma-3-270m-it) | `gemma3` | [`23cf460`](https://huggingface.co/unsloth/gemma-3-270m-it/tree/23cf460f6bb16954176b3ddcc8d4f250501458a9) |
| [pfnet/plamo-2.1-2b-cpt](https://huggingface.co/pfnet/plamo-2.1-2b-cpt) | `plamo2` | [`07d01cb`](https://huggingface.co/pfnet/plamo-2.1-2b-cpt/tree/07d01cbc359dc2748ac3fd56eb55efd9ef7f3a00) |
| [unsloth/gemma-3n-E2B-it](https://huggingface.co/unsloth/gemma-3n-E2B-it) | `gemma3n` | [`c4291af`](https://huggingface.co/unsloth/gemma-3n-E2B-it/tree/c4291af6285b4f90d88bdf6f9a634a8d2f262cc8) |
| [Motif-Technologies/Motif-2.6B](https://huggingface.co/Motif-Technologies/Motif-2.6B) | `Motif` | [`5b901f0`](https://huggingface.co/Motif-Technologies/Motif-2.6B/tree/5b901f07cdecaa3a3f55ad1a1a89ef78bf2beb4d) |
| [openbmb/MiniCPM4-8B](https://huggingface.co/openbmb/MiniCPM4-8B) | `minicpm` | [`bb2ae14`](https://huggingface.co/openbmb/MiniCPM4-8B/tree/bb2ae14cf59d4ca769c4e42ece54cc3b82a58ef7) |
| [openbmb/MiniCPM4-0.5B](https://huggingface.co/openbmb/MiniCPM4-0.5B) | `minicpm` | [`5253c7f`](https://huggingface.co/openbmb/MiniCPM4-0.5B/tree/5253c7fcc5e29e1cf3eacb59a58adf1ba4df8630) |
| [unsloth/gemma-3n-E4B-it](https://huggingface.co/unsloth/gemma-3n-E4B-it) | `gemma3n` | [`45e9fb1`](https://huggingface.co/unsloth/gemma-3n-E4B-it/tree/45e9fb1dd0e34db5ff9db1f43a49ac5d8e8b8778) |
| [arunmcops/Param-1-2.9B-Instruct-GGUF](https://huggingface.co/arunmcops/Param-1-2.9B-Instruct-GGUF) | `parambharatgen` | [`36bfaad`](https://huggingface.co/arunmcops/Param-1-2.9B-Instruct-GGUF/blob/36bfaad11e8c494d982517f48e004de641def42f/Param-1-2.9B-Instruct-Q8_0.gguf) |
| [XiaomiMiMo/MiMo-7B-RL](https://huggingface.co/XiaomiMiMo/MiMo-7B-RL) | `mimo` | [`732bc55`](https://huggingface.co/XiaomiMiMo/MiMo-7B-RL/tree/732bc55e9159c2f11dd049a700af0a3dbf916668) |
| [JetBrains/Mellum-4b-base](https://huggingface.co/JetBrains/Mellum-4b-base) | `llama` | [`83cce26`](https://huggingface.co/JetBrains/Mellum-4b-base/tree/83cce2605fbdf6a3868627e9b0a5924e0072b94d) |
| [OpenLLM-Korea/HyperCLOVAX-SEED-Text-Instruct-1.5B](https://huggingface.co/OpenLLM-Korea/HyperCLOVAX-SEED-Text-Instruct-1.5B) | `llama` | [`13591b1`](https://huggingface.co/OpenLLM-Korea/HyperCLOVAX-SEED-Text-Instruct-1.5B/tree/13591b1f42b96a5834639578935f987a8b4bf6d8) |
| [unsloth/gemma-3-1b-it](https://huggingface.co/unsloth/gemma-3-1b-it) | `gemma3` | [`5b11413`](https://huggingface.co/unsloth/gemma-3-1b-it/tree/5b11413a10db4e486ef16a20101fd028f8f2499c) |
| [unsloth/gemma-3-12b-it](https://huggingface.co/unsloth/gemma-3-12b-it) | `gemma3` | [`9478e66`](https://huggingface.co/unsloth/gemma-3-12b-it/tree/9478e665381f42974aa06177b019352fb6291876) |
| [unsloth/gemma-3-4b-it](https://huggingface.co/unsloth/gemma-3-4b-it) | `gemma3` | [`bf46152`](https://huggingface.co/unsloth/gemma-3-4b-it/tree/bf46152c47f5dd20b896357cb51abc4c03b8ee8c) |
| [pfnet/plamo-2-1b](https://huggingface.co/pfnet/plamo-2-1b) | `plamo2` | [`92c75fd`](https://huggingface.co/pfnet/plamo-2-1b/tree/92c75fd6eea9018bcb9c33ee8921589febe071fa) |
| [Aleph-Alpha/Bienenelfe-Mini](https://huggingface.co/Aleph-Alpha/Bienenelfe-Mini) | `bienenelfe1` | [`4c0e8a1`](https://huggingface.co/Aleph-Alpha/Bienenelfe-Mini/tree/4c0e8a1dcd3dbdf94ae16ec5eebb3cd19d9fc1d5) |
| [openbmb/MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B) | `minicpm5_moe` | [`060a326`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B/tree/060a32668a2363f99451509bac436c103e7c5268) |
| [LiquidAI/LFM3-1.7B](https://huggingface.co/LiquidAI/LFM3-1.7B) | `lfm3` | [`f72dfe9`](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/f72dfe953f534820b0cbbbff63b003fd2d43ced5) |
| [nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) | `dory` | [`ee517dd`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16/tree/ee517dd388a9b348890ae1e00dacc5eb4d0c750d) |
| [LiquidAI/LFM2.5-24B-A2B-FP8](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-FP8) | `lfm2_moe` | [`f54bf39`](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-FP8/tree/f54bf39547fd5b7955abb9fe8d1b151e31fbbddb) |
| [JetBrains/Mellum2.1-12B-A2.5B-Thinking](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking) | `mellum` | [`92ddae9`](https://huggingface.co/JetBrains/Mellum2.1-12B-A2.5B-Thinking/tree/92ddae9fc7665e9f801d141d2e5a6b2caf2460c4) |
| [openbmb/MiniCPM5-2B](https://huggingface.co/openbmb/MiniCPM5-2B) | `llama` | [`d51d4c6`](https://huggingface.co/openbmb/MiniCPM5-2B/tree/d51d4c66ed6602a87bb6db31e61f0517e04cac22) |
| [inclusionAI/Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny) | `bailing_hybrid` | [`9a98e35`](https://huggingface.co/inclusionAI/Ling-3.0-tiny/tree/9a98e35fe1c9ee255f78dd64771c7ae15a799481) |
| [ibm-granite/granite-4.2-8b](https://huggingface.co/ibm-granite/granite-4.2-8b) | `granite` | [`a704214`](https://huggingface.co/ibm-granite/granite-4.2-8b/tree/a7042144125ce5ae64f89610e8289647fc000b9a) |
| [ibm-granite/granite-4.2-3b](https://huggingface.co/ibm-granite/granite-4.2-3b) | `granite` | [`4e9c275`](https://huggingface.co/ibm-granite/granite-4.2-3b/tree/4e9c275e232f10211ec88644d106a1f6a1b60e06) |
| [ibm-granite/granite-4.2-30b-fp8](https://huggingface.co/ibm-granite/granite-4.2-30b-fp8) | `granite` | [`bee6d74`](https://huggingface.co/ibm-granite/granite-4.2-30b-fp8/tree/bee6d7463fd7064455f59ac480a3fcdcae5cb801) |
| [LiquidAI/LFM2.5-2.6B](https://huggingface.co/LiquidAI/LFM2.5-2.6B) | `lfm2` | [`3048f29`](https://huggingface.co/LiquidAI/LFM2.5-2.6B/tree/3048f2902ed66200b45e63a9610e026785fc3607) |
| [kakaocorp/kanana-2-3b-instruct](https://huggingface.co/kakaocorp/kanana-2-3b-instruct) | `qwen3` | [`6a5d788`](https://huggingface.co/kakaocorp/kanana-2-3b-instruct/tree/6a5d7889964c4c590299d16e309eabab1f73f8a9) |
| [ibm-granite/granite-swash-3b-a600m](https://huggingface.co/ibm-granite/granite-swash-3b-a600m) | `granitemoe_swa` | [`568a94f`](https://huggingface.co/ibm-granite/granite-swash-3b-a600m/tree/568a94fcfeff42a8cab9ee2ffea89fde12071282) |
| [ibm-granite/granite-swash-2b](https://huggingface.co/ibm-granite/granite-swash-2b) | `granite_swa` | [`af1e322`](https://huggingface.co/ibm-granite/granite-swash-2b/tree/af1e3227100b61088eead48389ab5409b5d0e39c) |
| [LiquidAI/LFM2.5-230M](https://huggingface.co/LiquidAI/LFM2.5-230M) | `lfm2` | [`40cb2ad`](https://huggingface.co/LiquidAI/LFM2.5-230M/tree/40cb2ad3b3044d5a41eee083a6103c8b523afa45) |
| [LiquidAI/LFM2.5-8B-A1B](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B) | `lfm2_moe` | [`dd83f5c`](https://huggingface.co/LiquidAI/LFM2.5-8B-A1B/tree/dd83f5cb02aa2938b66bba9a9998d38d0517c1f3) |
| [google/gemma-4-12B-it](https://huggingface.co/google/gemma-4-12B-it) | `gemma4_unified` | [`43c9d01`](https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d) |
| [openbmb/MiniCPM5-1B](https://huggingface.co/openbmb/MiniCPM5-1B) | `llama` | [`ac83f81`](https://huggingface.co/openbmb/MiniCPM5-1B/tree/ac83f813ba7da263c51a9f3ec37c2072597e54af) |
| [Zyphra/ZAYA1-8B](https://huggingface.co/Zyphra/ZAYA1-8B) | `zaya` | [`67d34da`](https://huggingface.co/Zyphra/ZAYA1-8B/tree/67d34da515b30409ee8daa67c3605c4402d03f6f) |
| [swiss-ai/Apertus-v1.1-1.5B-Instruct](https://huggingface.co/swiss-ai/Apertus-v1.1-1.5B-Instruct) | `apertus` | [`9e9d011`](https://huggingface.co/swiss-ai/Apertus-v1.1-1.5B-Instruct/tree/9e9d01154446a645d30f04174cf1515a38058be7) |
| [swiss-ai/Apertus-v1.1-0.5B-Instruct](https://huggingface.co/swiss-ai/Apertus-v1.1-0.5B-Instruct) | `apertus` | [`a140fd6`](https://huggingface.co/swiss-ai/Apertus-v1.1-0.5B-Instruct/tree/a140fd61fb57422c36a26301caea17edee799874) |
| [swiss-ai/Apertus-v1.1-4B-Instruct](https://huggingface.co/swiss-ai/Apertus-v1.1-4B-Instruct) | `apertus` | [`0d004ae`](https://huggingface.co/swiss-ai/Apertus-v1.1-4B-Instruct/tree/0d004ae50a03fda815ff7a091a89ab0baec94f3d) |
| [ibm-granite/granite-4.1-8b](https://huggingface.co/ibm-granite/granite-4.1-8b) | `granite` | [`1504002`](https://huggingface.co/ibm-granite/granite-4.1-8b/tree/1504002f650e656a0a3789d99574df12e3e94ed0) |
| [ibm-granite/granite-4.1-3b](https://huggingface.co/ibm-granite/granite-4.1-3b) | `granite` | [`c065040`](https://huggingface.co/ibm-granite/granite-4.1-3b/tree/c0650403e44e78ec0262dab1c90914c65b196c4e) |
| [ibm-granite/granite-4.1-30b-fp8](https://huggingface.co/ibm-granite/granite-4.1-30b-fp8) | `granite` | [`aa99937`](https://huggingface.co/ibm-granite/granite-4.1-30b-fp8/tree/aa99937ea2b8acf605601a0789ad2daea26b4c7e) |
| [LiquidAI/LFM2.5-350M](https://huggingface.co/LiquidAI/LFM2.5-350M) | `lfm2` | [`9921cd4`](https://huggingface.co/LiquidAI/LFM2.5-350M/tree/9921cd4d82c0e3986887aa4b376f9446729ef8a3) |
| [ai-sage/GigaChat3.1-10B-A1.8B-bf16](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-bf16) | `deepseek_v3` | [`189fff2`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B-bf16/tree/189fff27a1dee68473960c3d5bca53e0e07a3191) |
| [ai-sage/GigaChat3.1-10B-A1.8B](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B) | `deepseek_v3` | [`99ef74e`](https://huggingface.co/ai-sage/GigaChat3.1-10B-A1.8B/tree/99ef74e635fb6bf2509ff52760818ea10e8f72c8) |
| [nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16) | `nemotron_h` | [`dfaf35d`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16/tree/dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f) |
| [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it) | `gemma4` | [`4ecc2ba`](https://huggingface.co/google/gemma-4-E4B-it/tree/4ecc2ba63bcac23ba4a767fc87025b1450f84c9c) |
| [google/gemma-4-E2B-it](https://huggingface.co/google/gemma-4-E2B-it) | `gemma4` | [`4adf157`](https://huggingface.co/google/gemma-4-E2B-it/tree/4adf15748de9e1a0097b6274cee9c15836c41c37) |
| [Qwen/Qwen3.5-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8) | `qwen3_5_moe` | [`9d1823d`](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-FP8/tree/9d1823d2dee688a6b25e77009dc727688c44936e) |
| [Qwen/Qwen3.5-27B-FP8](https://huggingface.co/Qwen/Qwen3.5-27B-FP8) | `qwen3_5` | [`97f5941`](https://huggingface.co/Qwen/Qwen3.5-27B-FP8/tree/97f5941bf617e31c5e237364a8602ce3f03a551a) |
| [allenai/Olmo-Hybrid-Instruct-SFT-7B](https://huggingface.co/allenai/Olmo-Hybrid-Instruct-SFT-7B) | `olmo_hybrid` | [`15ec262`](https://huggingface.co/allenai/Olmo-Hybrid-Instruct-SFT-7B/tree/15ec262d91de5a2729e445a1c190c17573239a8a) |
| [Nanbeige/Nanbeige4.1-3B](https://huggingface.co/Nanbeige/Nanbeige4.1-3B) | `llama` | [`9c4555c`](https://huggingface.co/Nanbeige/Nanbeige4.1-3B/tree/9c4555c37921c0982af8fffeee1e0a6e6b953c4f) |
| [tiiuae/Falcon-H1-Tiny-90M-Instruct](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct) | `falcon_h1` | [`e638950`](https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct/tree/e6389502a0b12cd8da894b395ba5bf7436873b16) |
| [LiquidAI/LFM2.5-1.2B-Instruct](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct) | `lfm2` | [`b9d816a`](https://huggingface.co/LiquidAI/LFM2.5-1.2B-Instruct/tree/b9d816ab510f9a28dca37cb182e9da8b0226e13c) |
| [ai21labs/AI21-Jamba2-3B](https://huggingface.co/ai21labs/AI21-Jamba2-3B) | `jamba` | [`525c6c8`](https://huggingface.co/ai21labs/AI21-Jamba2-3B/tree/525c6c8e1d9f5bddedfbdc1dbb0ade2df84230c9) |
| [tencent/Youtu-LLM-2B](https://huggingface.co/tencent/Youtu-LLM-2B) | `youtu` | [`d69af0f`](https://huggingface.co/tencent/Youtu-LLM-2B/tree/d69af0fc88814aafe7528eda55b63283c7790931) |
| [nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8) | `nemotron_h` | [`9bee194`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-FP8/tree/9bee19446c0dfd01f356e10979d225b2a6621944) |
| [arcee-ai/Trinity-Nano-Preview](https://huggingface.co/arcee-ai/Trinity-Nano-Preview) | `afmoe` | [`e2ef4a3`](https://huggingface.co/arcee-ai/Trinity-Nano-Preview/tree/e2ef4a3bebfb265283736454a24c8fb07cd30e75) |
| [mistralai/Devstral-Small-2-24B-Instruct-2512](https://huggingface.co/mistralai/Devstral-Small-2-24B-Instruct-2512) | `ministral3` | [`d9ff3a2`](https://huggingface.co/mistralai/Devstral-Small-2-24B-Instruct-2512/tree/d9ff3a2e073c5593f4d4fef4513eb067e862839f) |
| [Nanbeige/Nanbeige4-3B-Thinking-2511](https://huggingface.co/Nanbeige/Nanbeige4-3B-Thinking-2511) | `llama` | [`396a1fb`](https://huggingface.co/Nanbeige/Nanbeige4-3B-Thinking-2511/tree/396a1fb7a5e1a87941b321b4da85bc510b424d00) |
| [allenai/Olmo-3-7B-Instruct](https://huggingface.co/allenai/Olmo-3-7B-Instruct) | `olmo3` | [`6e5971d`](https://huggingface.co/allenai/Olmo-3-7B-Instruct/tree/6e5971d9eba42665f5bd5a0fcf047f299ce1dccc) |
| [mistralai/Ministral-3-8B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16) | `ministral3` | [`fb3313d`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2) |
| [mistralai/Ministral-3-3B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16) | `ministral3` | [`ef287ce`](https://huggingface.co/mistralai/Ministral-3-3B-Instruct-2512-BF16/tree/ef287ce8b4b5f858eaf679e9d6402265beb8624f) |
| [mistralai/Ministral-3-14B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512) | `ministral3` | [`d5c22c8`](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512/tree/d5c22c88d8d86ab6a1eb7a0a804720a111810dee) |
| [ibm-granite/granite-4.0-h-350m](https://huggingface.co/ibm-granite/granite-4.0-h-350m) | `granitemoehybrid` | [`3b17b71`](https://huggingface.co/ibm-granite/granite-4.0-h-350m/tree/3b17b717b8f2f5d305b0a92c1491e239aeda19c8) |
| [ibm-granite/granite-4.0-h-1b](https://huggingface.co/ibm-granite/granite-4.0-h-1b) | `granitemoehybrid` | [`d18cca4`](https://huggingface.co/ibm-granite/granite-4.0-h-1b/tree/d18cca4c121edb87d022116d281ce212c9136f57) |
| [ibm-granite/granite-4.0-350m](https://huggingface.co/ibm-granite/granite-4.0-350m) | `granitemoehybrid` | [`bd8a149`](https://huggingface.co/ibm-granite/granite-4.0-350m/tree/bd8a1497065c0d6ba1ef19af6b0d2b14bacf71c2) |
| [ibm-granite/granite-4.0-1b](https://huggingface.co/ibm-granite/granite-4.0-1b) | `granitemoehybrid` | [`6a7381b`](https://huggingface.co/ibm-granite/granite-4.0-1b/tree/6a7381ba1f54d684ff508d991aeb7dc580157103) |
| [LiquidAI/LFM2-8B-A1B](https://huggingface.co/LiquidAI/LFM2-8B-A1B) | `lfm2_moe` | [`7ed1404`](https://huggingface.co/LiquidAI/LFM2-8B-A1B/tree/7ed1404fdf502a5446c1b67d4fe1533158d6f2ad) |
| [ai21labs/AI21-Jamba-Reasoning-3B](https://huggingface.co/ai21labs/AI21-Jamba-Reasoning-3B) | `jamba` | [`7524370`](https://huggingface.co/ai21labs/AI21-Jamba-Reasoning-3B/tree/7524370414253301341370beba35e3d549cbf5f3) |
| [LiquidAI/LFM2-2.6B](https://huggingface.co/LiquidAI/LFM2-2.6B) | `lfm2` | [`36ed799`](https://huggingface.co/LiquidAI/LFM2-2.6B/tree/36ed799f7024ef169ba92ffe184821835e15cc66) |
| [ibm-granite/granite-4.0-micro](https://huggingface.co/ibm-granite/granite-4.0-micro) | `granitemoehybrid` | [`56111ae`](https://huggingface.co/ibm-granite/granite-4.0-micro/tree/56111ae135df9c53a78c99028e7bc24035a9e979) |
| [ibm-granite/granite-4.0-h-tiny](https://huggingface.co/ibm-granite/granite-4.0-h-tiny) | `granitemoehybrid` | [`791e0d3`](https://huggingface.co/ibm-granite/granite-4.0-h-tiny/tree/791e0d3d28c86e106c9b6e0b4cecdee0375b6124) |
| [ibm-granite/granite-4.0-h-small-FP8](https://huggingface.co/ibm-granite/granite-4.0-h-small-FP8) | `granitemoehybrid` | [`9e3273d`](https://huggingface.co/ibm-granite/granite-4.0-h-small-FP8/tree/9e3273d970f0dfb1425b755c12378d937762a3c2) |
| [ibm-granite/granite-4.0-h-micro](https://huggingface.co/ibm-granite/granite-4.0-h-micro) | `granitemoehybrid` | [`d5f01a3`](https://huggingface.co/ibm-granite/granite-4.0-h-micro/tree/d5f01a3ea75f088947be3aae039f4ad52837dfde) |
| [inclusionAI/Ling-mini-2.0](https://huggingface.co/inclusionAI/Ling-mini-2.0) | `bailing_moe` | [`a810f64`](https://huggingface.co/inclusionAI/Ling-mini-2.0/tree/a810f6416bc4e1e29c9d7f271dd2fa7e56e71eab) |
| [swiss-ai/Apertus-8B-Instruct-2509](https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509) | `apertus` | [`b946d40`](https://huggingface.co/swiss-ai/Apertus-8B-Instruct-2509/tree/b946d40447b2b597999b9c86d44bee0b452c919f) |
| [nvidia/NVIDIA-Nemotron-Nano-9B-v2](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2) | `nemotron_h` | [`6533e8d`](https://huggingface.co/nvidia/NVIDIA-Nemotron-Nano-9B-v2/tree/6533e8de2c68e4536bf7c411d7a3ce5734111476) |
| [Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8) | `qwen3_moe` | [`dcaee4d`](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8/tree/dcaee4d4dfc5ee71ad501f01f530e5652438fde0) |
| [tencent/Hunyuan-0.5B-Instruct](https://huggingface.co/tencent/Hunyuan-0.5B-Instruct) | `hunyuan_v1_dense` | [`2359fb2`](https://huggingface.co/tencent/Hunyuan-0.5B-Instruct/tree/2359fb220c010e9d6d62c62d466f0eda179c2cf3) |
| [tencent/Hunyuan-1.8B-Instruct](https://huggingface.co/tencent/Hunyuan-1.8B-Instruct) | `hunyuan_v1_dense` | [`de94061`](https://huggingface.co/tencent/Hunyuan-1.8B-Instruct/tree/de940610ab5d45b4fedbd37e08444d0dc502837c) |
| [tencent/Hunyuan-4B-Instruct](https://huggingface.co/tencent/Hunyuan-4B-Instruct) | `hunyuan_v1_dense` | [`167d112`](https://huggingface.co/tencent/Hunyuan-4B-Instruct/tree/167d1128f3f49ab2b644afe494428526309f12cb) |
| [tencent/Hunyuan-7B-Instruct](https://huggingface.co/tencent/Hunyuan-7B-Instruct) | `hunyuan_v1_dense` | [`6fd6ecb`](https://huggingface.co/tencent/Hunyuan-7B-Instruct/tree/6fd6ecb05e76589bc43b79f49e3619445c6b4593) |
| [arcee-ai/AFM-4.5B](https://huggingface.co/arcee-ai/AFM-4.5B) | `arcee` | [`e84d197`](https://huggingface.co/arcee-ai/AFM-4.5B/tree/e84d19711eca5817c1608cb344d931bf05c966dd) |
| [kakaocorp/kanana-1.5-15.7b-a3b-instruct](https://huggingface.co/kakaocorp/kanana-1.5-15.7b-a3b-instruct) | `mixtral` | [`df9d415`](https://huggingface.co/kakaocorp/kanana-1.5-15.7b-a3b-instruct/tree/df9d415c38e198149a65957cb4dec6cf2a7ba162) |
| [trillionlabs/Tri-7B](https://huggingface.co/trillionlabs/Tri-7B) | `llama` | [`94e2cc8`](https://huggingface.co/trillionlabs/Tri-7B/tree/94e2cc881102428ab9be3df2366a09ac928c2c82) |
| [naver-hyperclovax/HyperCLOVAX-SEED-Think-14B](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-14B) | `hyperclovax` | [`9b74e35`](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Think-14B/tree/9b74e35d4c7e4ffec489f4171273caca8948a2b9) |
| [LGAI-EXAONE/EXAONE-4.0-1.2B](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B) | `exaone4` | [`3abf281`](https://huggingface.co/LGAI-EXAONE/EXAONE-4.0-1.2B/tree/3abf2810673c7c0778df64a73c2d52eab32d91c4) |
| [skt/A.X-3.1-Light](https://huggingface.co/skt/A.X-3.1-Light) | `llama` | [`9b41bb2`](https://huggingface.co/skt/A.X-3.1-Light/tree/9b41bb2406472634d8812c0b8931fa40fa9a6c3a) |
| [LiquidAI/LFM2-700M](https://huggingface.co/LiquidAI/LFM2-700M) | `lfm2` | [`86f49fc`](https://huggingface.co/LiquidAI/LFM2-700M/tree/86f49fc9a3800c3a325b7320bde179c318062583) |
| [LiquidAI/LFM2-350M](https://huggingface.co/LiquidAI/LFM2-350M) | `lfm2` | [`f37d3f5`](https://huggingface.co/LiquidAI/LFM2-350M/tree/f37d3f5c8c5484bc01dad379a595cf4c68c4e70e) |
| [LiquidAI/LFM2-1.2B](https://huggingface.co/LiquidAI/LFM2-1.2B) | `lfm2` | [`40f3da0`](https://huggingface.co/LiquidAI/LFM2-1.2B/tree/40f3da0d0164913923aee9462c23077868b816a3) |
| [HuggingFaceTB/SmolLM3-3B](https://huggingface.co/HuggingFaceTB/SmolLM3-3B) | `smollm3` | [`fcdab60`](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/tree/fcdab600285a1a9288ed2b08a38e2499bb9cca79) |
| [baidu/ERNIE-4.5-0.3B-PT](https://huggingface.co/baidu/ERNIE-4.5-0.3B-PT) | `ernie4_5` | [`b565cf6`](https://huggingface.co/baidu/ERNIE-4.5-0.3B-PT/tree/b565cf6caebdb7a1eadf00100857b1ed5e044f12) |
| [microsoft/Phi-tiny-MoE-instruct](https://huggingface.co/microsoft/Phi-tiny-MoE-instruct) | `phimoe` | [`2fe50e8`](https://huggingface.co/microsoft/Phi-tiny-MoE-instruct/tree/2fe50e88d0e2a5a132563815686ea0dcc8e252b5) |
| [microsoft/Phi-mini-MoE-instruct](https://huggingface.co/microsoft/Phi-mini-MoE-instruct) | `phimoe` | [`f620b32`](https://huggingface.co/microsoft/Phi-mini-MoE-instruct/tree/f620b32c0d3e8f7e76f57ccdaa88e0df8bc8bfcd) |
| [kakaocorp/kanana-1.5-8b-instruct-2505](https://huggingface.co/kakaocorp/kanana-1.5-8b-instruct-2505) | `llama` | [`c963a5f`](https://huggingface.co/kakaocorp/kanana-1.5-8b-instruct-2505/tree/c963a5f4f6496c749f94064a20b33028b0db9f19) |
| [kakaocorp/kanana-1.5-2.1b-instruct-2505](https://huggingface.co/kakaocorp/kanana-1.5-2.1b-instruct-2505) | `llama` | [`7df4bc3`](https://huggingface.co/kakaocorp/kanana-1.5-2.1b-instruct-2505/tree/7df4bc35ccd610e451809d7106e1c3cf82bfd44c) |
| [inclusionAI/Ling-lite-1.5](https://huggingface.co/inclusionAI/Ling-lite-1.5) | `bailing_moe` | [`ef1ac33`](https://huggingface.co/inclusionAI/Ling-lite-1.5/tree/ef1ac33ce4c3dca4bc01873b2030e6a264c5ef99) |
| [tiiuae/Falcon-H1-7B-Instruct](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct) | `falcon_h1` | [`41e72f2`](https://huggingface.co/tiiuae/Falcon-H1-7B-Instruct/tree/41e72f27effbab80cd45b6e884688452253a3686) |
| [tiiuae/Falcon-H1-3B-Instruct](https://huggingface.co/tiiuae/Falcon-H1-3B-Instruct) | `falcon_h1` | [`01087ec`](https://huggingface.co/tiiuae/Falcon-H1-3B-Instruct/tree/01087ec4c132d7f186908716b3530ea187f062a1) |
| [tiiuae/Falcon-H1-1.5B-Instruct](https://huggingface.co/tiiuae/Falcon-H1-1.5B-Instruct) | `falcon_h1` | [`80ebc50`](https://huggingface.co/tiiuae/Falcon-H1-1.5B-Instruct/tree/80ebc50d7799a440b96c93bb6686a3924a09b0cb) |
| [tiiuae/Falcon-H1-1.5B-Deep-Instruct](https://huggingface.co/tiiuae/Falcon-H1-1.5B-Deep-Instruct) | `falcon_h1` | [`b664863`](https://huggingface.co/tiiuae/Falcon-H1-1.5B-Deep-Instruct/tree/b6648636ddc906688974282de6e7a243395f5423) |
| [tiiuae/Falcon-H1-0.5B-Instruct](https://huggingface.co/tiiuae/Falcon-H1-0.5B-Instruct) | `falcon_h1` | [`8f2587c`](https://huggingface.co/tiiuae/Falcon-H1-0.5B-Instruct/tree/8f2587ca06bff78d8fa1adfccbe8c24d5f86b368) |
| [allenai/OLMo-2-0425-1B-Instruct](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct) | `olmo2` | [`48d788e`](https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct/tree/48d788eca847d4d7548f375ad03d3c9312f6139e) |
| [Qwen/Qwen3-30B-A3B-FP8](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8) | `qwen3_moe` | [`d206ba7`](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/tree/d206ba732169f29bb77fbf80fc2c4b81d4d30782) |
| [Qwen/Qwen3-32B-FP8](https://huggingface.co/Qwen/Qwen3-32B-FP8) | `qwen3` | [`aa55da1`](https://huggingface.co/Qwen/Qwen3-32B-FP8/tree/aa55da1ecc13d006e8b8e4f54579b1ea8c3db2df) |
| [ByteDance-Seed/Seed-Coder-8B-Instruct](https://huggingface.co/ByteDance-Seed/Seed-Coder-8B-Instruct) | `llama` | [`1c5af72`](https://huggingface.co/ByteDance-Seed/Seed-Coder-8B-Instruct/tree/1c5af72afa21c22c9272a0b60a3a404195e88fcd) |
| [naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B) | `llama` | [`3da5046`](https://huggingface.co/naver-hyperclovax/HyperCLOVAX-SEED-Text-Instruct-0.5B/tree/3da5046fb0195d14f2497de198136987d35fd644) |
| [tiiuae/Falcon-E-1B-Instruct](https://huggingface.co/tiiuae/Falcon-E-1B-Instruct) | `llama` | [`d201673`](https://huggingface.co/tiiuae/Falcon-E-1B-Instruct/tree/d20167318084c330b205e221eceed19354197bdc) |
| [tiiuae/Falcon-E-3B-Instruct](https://huggingface.co/tiiuae/Falcon-E-3B-Instruct) | `llama` | [`deeb1e5`](https://huggingface.co/tiiuae/Falcon-E-3B-Instruct/tree/deeb1e557f4eee27f0ebb2389604b8a67c56a74b) |
| [microsoft/bitnet-b1.58-2B-4T](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) | `bitnet` | [`04c3b9a`](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T/tree/04c3b9ad9361b824064a1f25ea60a8be9599b127) |
| [ibm-granite/granite-3.3-8b-instruct](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct) | `granite` | [`51dd4bc`](https://huggingface.co/ibm-granite/granite-3.3-8b-instruct/tree/51dd4bc2ade4059a6bd87649d68aa11e4fb2529b) |
| [ibm-granite/granite-3.3-2b-instruct](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct) | `granite` | [`707f574`](https://huggingface.co/ibm-granite/granite-3.3-2b-instruct/tree/707f574c62054322f6b5b04b6d075f0a8f05e0f0) |
| [ByteDance-Seed/academic-ds-9B](https://huggingface.co/ByteDance-Seed/academic-ds-9B) | `deepseek_v3` | [`2a20572`](https://huggingface.co/ByteDance-Seed/academic-ds-9B/tree/2a205727f616995ad4aba57806f8e2d0d2f28743) |
| [microsoft/Phi-4-reasoning](https://huggingface.co/microsoft/Phi-4-reasoning) | `phi3` | [`1de18ec`](https://huggingface.co/microsoft/Phi-4-reasoning/tree/1de18ec97600877ce63dbf60c73b998da99f0195) |
| [trillionlabs/Tri-1.9B-Base](https://huggingface.co/trillionlabs/Tri-1.9B-Base) | `llama` | [`08598ff`](https://huggingface.co/trillionlabs/Tri-1.9B-Base/tree/08598ff6e3f2a00bd7fc7cd48eb3aa3d68424e4f) |
| [trillionlabs/Tri-0.5B-Base](https://huggingface.co/trillionlabs/Tri-0.5B-Base) | `llama` | [`48b5dba`](https://huggingface.co/trillionlabs/Tri-0.5B-Base/tree/48b5dbae69295173c78089588f0d0e869ea0927e) |
| [zai-org/GLM-4-9B-0414](https://huggingface.co/zai-org/GLM-4-9B-0414) | `glm4` | [`645b848`](https://huggingface.co/zai-org/GLM-4-9B-0414/tree/645b8482494e31b6b752272bf7f7f273ef0f3caf) |
| [yandex/YandexGPT-5-Lite-8B-instruct](https://huggingface.co/yandex/YandexGPT-5-Lite-8B-instruct) | `llama` | [`b556811`](https://huggingface.co/yandex/YandexGPT-5-Lite-8B-instruct/tree/b556811768376b46c69caab60c4d1b69df9faaa1) |
| [LGAI-EXAONE/EXAONE-Deep-2.4B](https://huggingface.co/LGAI-EXAONE/EXAONE-Deep-2.4B) | `exaone` | [`69d80cd`](https://huggingface.co/LGAI-EXAONE/EXAONE-Deep-2.4B/tree/69d80cdf4784e2c182854d83e9b2d02494626a3e) |
| [LGAI-EXAONE/EXAONE-Deep-7.8B](https://huggingface.co/LGAI-EXAONE/EXAONE-Deep-7.8B) | `exaone` | [`8a12067`](https://huggingface.co/LGAI-EXAONE/EXAONE-Deep-7.8B/tree/8a120673fc7309b55be2175a2e61f9a0839e4f61) |
| [inclusionAI/Ling-lite](https://huggingface.co/inclusionAI/Ling-lite) | `bailing_moe` | [`d80333a`](https://huggingface.co/inclusionAI/Ling-lite/tree/d80333a0f637caa11a37629af46e0c0cf387de45) |
| [moonshotai/Moonlight-16B-A3B-Instruct](https://huggingface.co/moonshotai/Moonlight-16B-A3B-Instruct) | `deepseek_v3` | [`4e735b0`](https://huggingface.co/moonshotai/Moonlight-16B-A3B-Instruct/tree/4e735b07a89f73647dfab71ab91b840f362ede5b) |
| [microsoft/Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct) | `phi3` | [`cfbefac`](https://huggingface.co/microsoft/Phi-4-mini-instruct/tree/cfbefacb99257ffa30c83adab238a50856ac3083) |
| [ibm-granite/granite-3.2-8b-instruct](https://huggingface.co/ibm-granite/granite-3.2-8b-instruct) | `granite` | [`610d8c6`](https://huggingface.co/ibm-granite/granite-3.2-8b-instruct/tree/610d8c6ee9c84ce51f6dfd7bc5c0215d95d49695) |
| [ibm-granite/granite-3.2-2b-instruct](https://huggingface.co/ibm-granite/granite-3.2-2b-instruct) | `granite` | [`641593c`](https://huggingface.co/ibm-granite/granite-3.2-2b-instruct/tree/641593c3b25bec0b1efe9f0f7d7a67f7243f86a3) |
| [allenai/OLMoE-1B-7B-0125-Instruct](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct) | `olmoe` | [`b89a7c4`](https://huggingface.co/allenai/OLMoE-1B-7B-0125-Instruct/tree/b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e) |
| [openai/gpt-oss-20b](https://huggingface.co/openai/gpt-oss-20b) | `gpt_oss` | [`6cee5e8`](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee) |
| [deepseek-ai/DeepSeek-R1-Distill-Llama-8B](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B) | `llama` | [`6a6f4aa`](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/tree/6a6f4aa4197940add57724a7707d069478df56b1) |
| [internlm/internlm3-8b-instruct](https://huggingface.co/internlm/internlm3-8b-instruct) | `internlm3` | [`28c9941`](https://huggingface.co/internlm/internlm3-8b-instruct/tree/28c99415adaf61767bd1c619f4f99f308fdfd223) |
| [HuggingFaceTB/SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) | `llama` | [`31b70e2`](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674) |
| [Qwen/Qwen3.8-27B-FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8) | `qwen3_5` | [`c3a462c`](https://huggingface.co/Qwen/Qwen3.8-27B-FP8/tree/c3a462cc3d38cf351f3b26cbd763469eeb74ef81) |
| [Qwen/Qwen3.6-27B-FP8](https://huggingface.co/Qwen/Qwen3.6-27B-FP8) | `qwen3_5` | [`a56219b`](https://huggingface.co/Qwen/Qwen3.6-27B-FP8/tree/a56219b8202864dc6d3e565be5ff1eea01f54cb4) |
| [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) | `qwen3_5` | [`c202236`](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a) |
| [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | `qwen3_5` | [`851bf6e`](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) |
| [Qwen/Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) | `qwen3_5` | [`15852e8`](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) |
| [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | `qwen3_5` | [`2fc0636`](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) |
| [Qwen/Qwen3.6-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8) | `qwen3_5_moe` | [`c653bba`](https://huggingface.co/Qwen/Qwen3.6-35B-A3B-FP8/tree/c653bba46dfa06e9658dcc0b0dc87fe4685f14a2) |
| [Qwen/Qwen3-14B-FP8](https://huggingface.co/Qwen/Qwen3-14B-FP8) | `qwen3` | [`9a283b4`](https://huggingface.co/Qwen/Qwen3-14B-FP8/tree/9a283b4a5efbc09ce247e0ae5b02b744739e525a) |
| [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) | `qwen3` | [`b968826`](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218) |
| [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) | `qwen3` | [`1cfa9a7`](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) |
| [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | `qwen3` | [`70d244c`](https://huggingface.co/Qwen/Qwen3-1.7B/tree/70d244cc86ccca08cf5af4e1e306ecf908b1ad5e) |
| [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) | `qwen2` | [`989aa79`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) |
| [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | `qwen3` | [`c1899de`](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca) |

**Qwen3.5-35B-A3B in FP8 once gave another result:** 1,300 of 1,310 in `F32`, on a rented
RTX A6000. On an A40, the same version of `llm` matches exactly. Eight more runs, with the
model opened five times and other work on the GPU, gave the same bits each time.
Transformers' own `BF16` result was also a little different on the first machine. The cause
is not known.

Meta's own Llama files need a form to be filled in first, so two other models with
the same layout stand in for them. The one from DeepSeek has the position settings
of Llama 3.1.

## Smaller versions

The versions with 8 and 4 bits, among them all GGUF files, were compared with the original as `llm`
runs it. Each one read a text of about 500 tokens, and answered a question on an NVIDIA A40. All
answers were right, and the base models continued a sentence. Phi-4-reasoning needs the settings of its publisher for that: with a temperature
of 0, it repeats its reasoning without an end. The table shows how much worse they predict the next token of the text than
the original, as the difference of the average loss (cross-entropy):

| Version | Models | Middle | Most |
|---|---|---|---|
| `fp8` | 23 | -0.005 | 0.014 |
| `q8_0` | 54 | 0.001 | 0.042 |
| `q4_k_m` | 65 | 0.025 | 0.179 |

The versions of 41 newer models were measured later in the same way:

| Version | Models | Middle | Most |
|---|---|---|---|
| `fp8` | 8 | 0.009 | 0.013 |
| `q8_0` | 10 | 0.002 | 0.009 |
| `q4_k_m` | 15 | 0.047 | 0.088 |

Small models lose the most. The most in 4 bits is Granite 4.0 H 350M. `q4_0` is not in the table,
because publishers trained these versions once more, so they are not copies of the original. For
Hunyuan and Gemma 3, the text begins with the start token, as each chat does. Without it, they predict
plain text badly, also in Transformers. The same is true for openPangu.

## Chat templates

[`templates.py`](../tests/templates.py) fills in the chat templates of 133 published models
with Transformers 5.27: 17 chats each, with system messages, reasoning, several
languages and unusual orders. **All 2,261 prompts are the same here,** or refused by both.
Most of these models cannot run in `llm` yet, but their templates already work. 33 newer models were
compared later with 22 chats each, now with tools as well: all 726 prompts are the same.

With Qwen3-0.6B in `F32`, six whole answers were also compared, with and without
reasoning, in English, Chinese and Russian. Reasoning, text and number of tokens are the
same as in Transformers.

## Pictures

[`pictures.py`](../tests/pictures.py) gives the same pictures to Transformers and to `llm`: a PNG, a
JPEG and a WebP file of different sizes. The pixels that go into the model are the same, without
exception, and so are the number and the places of the tokens. The table shows how far the vectors
that the encoder makes of them are apart on average, in `F32` on an NVIDIA A40:

| Model | Original | GGUF |
|---|---|---|
| gemma-4-E2B-it | 0.000003 | 0.000003 |
| Ministral-3-3B-Instruct | 0.000018 | 0.000016 |
| Qwen3.5-0.8B | 0.000013 to 0.0117 | |

For Qwen3.5, the largest difference comes from rounding in Transformers. Compared with a calculation
in 64 bits, `llm` is 0.00003 away.

Google trained a small part of the encoder again for the 4-bit version of Gemma 4, so its vectors are
not the ones of the original.

## Speed

Tokens per second in `BF16`, one step at a time, with the best token copied back
to the CPU after each step:

On an NVIDIA A40:

| Model | 1 sequence | 64 sequences | A prompt of 2048 tokens |
|---|---|---|---|
| Bienenelfe-Mini | 169 | 3,371 | 20,877 |
| MiniCPM5-15B-A2.5B | 91 | 627 | 8,305 |
| LFM3-1.7B | 126 | 6,014 | 27,777 |
| NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 | 44 | 1,937 | 6,825 |
| LFM2.5-24B-A2B, FP8 | 102 | 1,342 | 8,069 |
| Mellum2.1-12B-A2.5B-Thinking | 112 | 622 | 10,083 |
| MiniCPM5-2B | 79 | 3,814 | 16,133 |
| Ling-3.0-tiny | 142 | 1,539 | 13,979 |
| granite-4.2-8b | 31 | 1,541 | 5,725 |
| granite-4.2-3b | 66 | 3,001 | 13,613 |
| LFM2.5-2.6B | 89 | 4,681 | 18,258 |
| kanana-2-3b-instruct | 70 | 3,354 | 13,590 |
| granite-swash-3b-a600m | 197 | 2,835 | 31,474 |
| granite-swash-2b | 91 | 4,708 | 23,108 |
| LFM2.5-230M | 619 | 26,659 | 179,976 |
| LFM2.5-8B-A1B | 123 | 924 | 12,388 |
| gemma-4-12B-it | 23 | 1,118 | 3,740 |
| MiniCPM5-1B | 216 | 9,509 | 44,386 |
| ZAYA1-8B | 81 | 1,390 | 12,539 |
| Apertus-v1.1-1.5B-Instruct | 157 | 7,542 | 40,072 |
| Apertus-v1.1-0.5B-Instruct | 438 | 18,921 | 92,193 |
| Apertus-v1.1-4B-Instruct | 81 | 3,919 | 14,747 |
| granite-4.1-8b | 31 | 1,523 | 5,568 |
| granite-4.1-3b | 65 | 2,946 | 13,281 |
| granite-4.1-30b, FP8 | 17 | 230 | 1,504 |
| LFM2.5-350M | 470 | 21,215 | 118,164 |
| GigaChat3.1-10B-A1.8B | 106 | 1,197 | 10,324 |
| GigaChat3.1-10B-A1.8B, FP8 | 144 | 2,020 | 11,480 |
| AI21-Jamba2-3B | 81 | 3,185 | 9,138 |
| Youtu-LLM-2B | 113 | 4,581 | 19,972 |
| Trinity-Nano-Preview | 126 | 1,725 | 19,959 |
| AI21-Jamba-Reasoning-3B | 81 | 3,189 | 9,104 |
| Ling-mini-2.0 | 172 | 1,591 | 14,213 |
| Apertus-8B-Instruct-2509 | 38 | 1,965 | 6,770 |
| Hunyuan-0.5B-Instruct | 329 | 12,759 | 59,169 |
| Hunyuan-1.8B-Instruct | 104 | 5,320 | 24,028 |
| Hunyuan-4B-Instruct | 63 | 2,934 | 10,622 |
| Hunyuan-7B-Instruct | 37 | 1,857 | 6,807 |
| AFM-4.5B | 63 | 3,169 | 11,172 |
| kanana-1.5-15.7b-a3b-instruct | 93 | 481 | 7,843 |
| HyperCLOVAX-SEED-Think-14B | 21 | 1,016 | 3,572 |
| EXAONE-4.0-1.2B | 179 | 8,042 | 31,570 |
| SmolLM3-3B | 80 | 2,969 | 13,887 |
| ERNIE-4.5-0.3B-PT | 497 | 21,146 | 94,681 |
| Phi-tiny-MoE-instruct | 105 | 1,850 | 20,417 |
| Phi-mini-MoE-instruct | 76 | 1,012 | 11,144 |
| kanana-1.5-2.1b-instruct-2505 | 120 | 4,907 | 18,739 |
| Ling-lite-1.5 | 99 | 621 | 8,523 |
| HyperCLOVAX-SEED-Text-Instruct-0.5B | 356 | 13,222 | 52,841 |
| Falcon-E-1B-Instruct | 203 | 8,297 | 21,543 |
| Falcon-E-3B-Instruct | 132 | 5,059 | 12,282 |
| bitnet-b1.58-2B-4T | 130 | 5,117 | 15,079 |
| Phi-4-reasoning | 21 | 1,097 | 3,767 |
| GLM-4-9B-0414 | 32 | 1,618 | 5,696 |
| EXAONE-Deep-2.4B | 108 | 4,698 | 19,121 |
| EXAONE-Deep-7.8B | 39 | 1,929 | 6,644 |
| Ling-lite | 99 | 620 | 8,502 |
| Moonlight-16B-A3B-Instruct | 86 | 665 | 8,614 |
| Phi-4-mini-instruct | 70 | 3,319 | 13,004 |
| NVIDIA-Nemotron-3-Nano-4B | 63 | 1,678 | 8,165 |
| gemma-4-E4B-it | 47 | 2,206 | 9,090 |
| gemma-4-E2B-it | 86 | 3,354 | 14,691 |
| Qwen3.5-35B-A3B, FP8 | 76 | 957 | 5,479 |
| Qwen3.5-27B, FP8 | 17 | 229 | 1,612 |
| Olmo-Hybrid-Instruct-SFT-7B | 34 | 1,318 | 5,936 |
| Nanbeige4.1-3B | 67 | 3,518 | 14,124 |
| Falcon-H1-Tiny-90M-Instruct | 346 | 11,379 | 38,670 |
| LFM2.5-1.2B-Instruct | 195 | 9,762 | 40,566 |
| NVIDIA-Nemotron-3-Nano-30B-A3B, FP8 | 85 | 901 | 5,554 |
| Devstral-Small-2-24B-Instruct-2512, FP8 | 22 | 296 | 2,039 |
| Nanbeige4-3B-Thinking-2511 | 68 | 3,541 | 14,144 |
| Olmo-3-7B-Instruct | 37 | 1,745 | 6,901 |
| Ministral-3-8B-Instruct-2512 | 33 | 1,658 | 6,179 |
| Ministral-3-3B-Instruct-2512 | 71 | 3,359 | 13,406 |
| Ministral-3-14B-Instruct-2512, FP8 | 37 | 522 | 3,569 |
| granite-4.0-h-350m | 249 | 6,468 | 25,815 |
| granite-4.0-h-1b | 109 | 2,605 | 13,160 |
| granite-4.0-350m | 331 | 12,022 | 88,690 |
| granite-4.0-1b | 117 | 5,292 | 22,404 |
| LFM2-8B-A1B | 131 | 905 | 12,178 |
| LFM2-2.6B | 93 | 4,878 | 18,380 |
| granite-4.0-micro | 65 | 2,944 | 13,236 |
| granite-4.0-h-tiny | 91 | 986 | 8,553 |
| granite-4.0-h-small, FP8 | 41 | 434 | 2,177 |
| granite-4.0-h-micro | 63 | 1,772 | 9,048 |
| NVIDIA-Nemotron-Nano-9B-v2 | 30 | 855 | 4,437 |
| Qwen3-Coder-30B-A3B-Instruct, FP8 | 91 | 1,148 | 5,380 |
| Tri-7B | 37 | 1,699 | 6,998 |
| A.X-3.1-Light | 38 | 1,774 | 6,982 |
| LFM2-700M | 277 | 12,064 | 60,525 |
| LFM2-350M | 472 | 21,215 | 119,356 |
| LFM2-1.2B | 194 | 9,791 | 40,615 |
| kanana-1.5-8b-instruct-2505 | 35 | 1,752 | 6,631 |
| Falcon-H1-7B-Instruct | 30 | 875 | 3,607 |
| Falcon-H1-3B-Instruct | 60 | 1,269 | 6,333 |
| Falcon-H1-1.5B-Instruct | 112 | 2,238 | 9,811 |
| Falcon-H1-1.5B-Deep-Instruct | 70 | 1,502 | 7,203 |
| Falcon-H1-0.5B-Instruct | 156 | 4,066 | 18,457 |
| OLMo-2-0425-1B-Instruct | 176 | 8,426 | 35,729 |
| Qwen3-30B-A3B, FP8 | 92 | 1,263 | 5,437 |
| Qwen3-32B, FP8 | 15 | 205 | 1,394 |
| Seed-Coder-8B-Instruct | 33 | 1,440 | 6,592 |
| granite-3.3-8b-instruct | 32 | 1,544 | 5,592 |
| granite-3.3-2b-instruct | 84 | 3,601 | 15,639 |
| academic-ds-9B | 110 | 819 | 10,374 |
| Tri-1.9B-Base | 143 | 6,325 | 28,563 |
| Tri-0.5B-Base | 381 | 13,897 | 97,587 |
| YandexGPT-5-Lite-8B-instruct | 35 | 1,776 | 6,628 |
| OLMoE-1B-7B-0125-Instruct | 179 | 1,075 | 13,956 |
| internlm3-8b-instruct | 34 | 1,784 | 5,685 |

On an NVIDIA RTX A6000:

| Model | 1 sequence | 64 sequences | A prompt of 2048 tokens |
|---|---|---|---|
| Qwen3.6-27B, FP8 | 20 | 280 | 1,691 |
| Qwen3.5-4B | 62 | 2,278 | 9,486 |
| Qwen3.5-2B | 129 | 4,956 | 19,316 |
| Qwen3.6-35B-A3B, FP8 | 85 | 1,138 | 5,752 |
| Qwen3-14B, FP8 | 39 | 583 | 3,440 |
| Qwen3-8B | 40 | 2,026 | 6,657 |
| Qwen3-4B | 70 | 3,363 | 11,609 |
| Qwen3-1.7B | 148 | 6,815 | 25,824 |

On an NVIDIA L40S:

| Model | 1 sequence | 64 sequences | A prompt of 2048 tokens |
|---|---|---|---|
| gpt-oss-20b, MXFP4 | 106 | 1,314 | 9,521 |
| DeepSeek-R1-Distill-Llama-8B | 45 | 2,282 | 11,705 |
| SmolLM2-1.7B-Instruct | 165 | 7,428 | 44,304 |
| Qwen3-0.6B | 301 | 13,230 | 79,161 |
| Qwen3-30B-A3B, FP8 | 95 | 891 | 7,393 |

## Do it yourself

```sh
python tests/reference.py real FOLDER TEXT reference.data
cargo run --release --features cuda,fetch --example compare FOLDER reference.data
```

This needs PyTorch and Transformers. For a model that is larger than the memory, use
`layers` in place of `real`. It loads one layer at a time and gives the same scores. It
also works for FP8, where Transformers itself stops with an error.
