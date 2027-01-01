"""Prints the entry of a model, from its pages on Hugging Face.

    python docs/publishers/facts.py Qwen/Qwen3-8B

Needs only Python. Set HF_TOKEN for models with terms that you have accepted. Look at the
versions before you use them, and compare `reasoning` with the model card. Always set `support`
by hand.
"""

import json
import math
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

HUB = "https://huggingface.co"
OTHER = "unsloth"
# How many bits a weight has, for each format that can be the original
BITS = {"f32": 32, "bf16": 16, "f16": 16, "fp8": 8, "mxfp8": 8, "int8": 8}
BITS |= {"nvfp4": 4, "mxfp4": 4, "int4": 4, "bitnet": 2}
GGUF = ("q8_0", "q4_0", "q4_k_m")
# Other formats and tools in the names of pages
COPIES = [*BITS, *GGUF, "gguf", "qat", "awq", "gptq", "mlx", "bnb", "unquantized", r"\dbit"]
COPIES.remove("bitnet")
# Files in GGUF repos which are not the model
PARTS = r"mmproj|imatrix|(^|[/_-])mtp|draft|eagle|dflash|(^|[-_/.])ud[-_]"


def get(path):
    request = urllib.request.Request(HUB + path)
    if token := os.environ.get("HF_TOKEN"):
        request.add_unredirected_header("Authorization", "Bearer " + token)
    with urllib.request.urlopen(request, timeout=60) as answer:
        return json.load(answer)


def config(page):
    try:
        return get(f"/{page}/resolve/main/config.json")
    except urllib.error.HTTPError as error:
        print(f"# no config.json: {error}", file=sys.stderr)
        return {}


def template(page, files):
    """The chat template of a model, or nothing"""
    link = f"/{page}/resolve/main/"
    try:
        if "chat_template.jinja" in files:
            with urllib.request.urlopen(HUB + link + "chat_template.jinja", timeout=60) as answer:
                return answer.read().decode()
        for file in ("tokenizer_config.json", "chat_template.json"):
            if file in files and (found := get(link + file).get("chat_template")):
                return found if isinstance(found, str) else json.dumps(found)
    except urllib.error.HTTPError as error:
        print(f"# no chat template: {error}", file=sys.stderr)
    return ""


def modalities(config):
    """What a model reads, by the parts in its settings"""
    parts = {"image": "vision_config|vision_tower|image_token", "video": "video_token"}
    parts["audio"] = "audio_config|audio_token|speech_config|sound_config"
    used = " ".join(key for key, value in config.items() if value is not None)
    return ["text", *(name for name, keys in parts.items() if re.search(keys, used))]


def capabilities(source):
    """What a model can do, by its chat template"""
    if re.search(r"\btools\b", source) and re.search("tool_call|function_call", source):
        yield "tools"
    if re.search(r"enable_thinking|reasoning_effort|\bthinking\b|<think>", source):
        yield "reasoning"


def text_part(config):
    """The settings for text, if the model also reads pictures or sound"""
    names = ("text_config", "llm_config", "language_config")
    return next((config[name] for name in names if isinstance(config.get(name), dict)), config)


def first(config, *names):
    return next((config[name] for name in names if isinstance(config.get(name), int)), None)


def number(count):
    if count < 1e9:
        return f"{count / 1e6:.0f}M"
    return f"{float(f'{count / 1e9:.3g}'):.10g}B"


def weights(size):
    """How many weights a size stands for, such as 350m, 1.7b, e2b or 7x7b"""
    factors = [float(factor) for factor in re.findall(r"[\d.]+", size)]
    return math.prod(factors) * {"m": 1e6, "b": 1e9, "t": 1e12}[size[-1]]


def our_name(official, count):
    """The rule is in the README. tests/publishers.rs has it, too."""
    size = r"(e?\d+(\.\d+)?|\d+x\d+)[mbt]"
    dropped = {"nvidia", "instruct", "it", "chat", "sft", "pt", *BITS, *GGUF} - {"bitnet"}
    name, sizes = [], []
    words = official.lower().replace("_", "-").split("-")
    # `7a1b` is the same as `7b-a1b`.
    words = [re.sub(r"^([\d.]+)a[\d.]+b$", r"\1b", word) for word in words]
    for word, following in zip(words, [*words[1:], ""]):
        is_month = re.fullmatch(r"\d\d", word) and re.fullmatch(r"\d{4}", following)
        if word in dropped or is_month or re.fullmatch(r"\d{4,}|a[\d.]+[mbt]|\d+e", word):
            continue
        if re.fullmatch(size, word):
            if not re.fullmatch(r"\d+e", following):
                sizes.append(word)
        elif name and re.fullmatch(r"\d+(\.\d+)*n?", word):
            name[-1] += word
        else:
            name.append(word)
    if len(sizes) > 1 and count:
        sizes.sort(key=lambda size: abs(math.log(weights(size) / count)))
    if not sizes and count:
        unit, letter = (1e12, "t") if count >= 1e12 else (1e9, "b") if count >= 1e9 else (1e6, "m")
        value = count / unit
        value = f"{value:.0f}" if value >= 10 else f"{value:.1f}".removesuffix(".0")
        sizes = [value + letter]
    return f"{'-'.join(name)}:{sizes[0] if sizes else '?'}"


def weight_format(name, info):
    """The format of a page, by its name or by its weights"""
    files = [file["rfilename"] for file in info.get("siblings", [])]
    if not any(file.endswith(".safetensors") for file in files):
        return None
    if re.search(r"[-_.](mlx|qat|awq|gptq|bnb|\dbit)(?=$|[-_.])", name, re.IGNORECASE):
        return None
    for word in BITS:
        if word != "bitnet" and re.search(rf"[-_.]{word}(?=$|[-_.])", name, re.IGNORECASE):
            return word
    config = info.get("config", {}).get("quantization_config", {})
    method = config.get("quant_method", "").lower()
    if method:
        return method if method in BITS else f"{method}?"
    types = info.get("safetensors", {}).get("parameters", {})
    return max(types, key=types.get).lower() if types else None


def stem(name):
    """Without the formats, and the same for all copies of a model"""
    words, old = "|".join(COPIES), None
    while name != old:
        old, name = name, re.sub(rf"[-_.]({words})(?=$|[-_.])", "", name, flags=re.IGNORECASE)
    return name.lower().removeprefix("nvidia-")


def copies(account, name):
    """The pages of an account with the weights of this model"""
    parts = ("sha", "siblings", "createdAt", "config", "safetensors", "gated")
    query = [("author", account), ("search", stem(name)), ("limit", 100)]
    query += [("expand[]", part) for part in parts]
    found = get("/api/models?" + urllib.parse.urlencode(query))
    found = [copy for copy in found if stem(copy["id"].split("/")[1]) == stem(name)]
    return sorted(found, key=lambda copy: len(copy["id"]))


def gguf(pages, version, is_trained=False):
    """The link of the first file in this version"""
    end = rf"(?<![a-z0-9]){version}(-it)?(\.gguf)?(-00001-of-\d+)?\.gguf$"
    for page in pages:
        files = [file["rfilename"] for file in page["siblings"]]
        files = [file for file in files if re.search(end, file, re.IGNORECASE)]
        for file in sorted(files, key=len):
            name = f"{page['id']}/{file}"
            if re.search(PARTS, file, re.IGNORECASE):
                continue
            if not is_trained or re.search("qa[td]", name, re.IGNORECASE):
                return f"{HUB}/{page['id']}/blob/{page['sha']}/{file}"
    return None


def versions(name, own, other):
    pages = {}
    for page in own:
        pages.setdefault(weight_format(page["id"], page), page)
    for kind in [kind for kind in pages if kind and kind not in BITS]:
        print(f"# {pages[kind]['id']}: what is {kind}", file=sys.stderr)
    known = sorted((kind for kind in pages if kind in BITS), key=lambda kind: -BITS[kind])
    if not known:
        return
    link = lambda kind: f"{HUB}/{pages[kind]['id']}/tree/{pages[kind]['sha']}"
    original = known[0]
    yield original, link(original)
    if BITS[original] > 8:
        if "fp8" in pages:
            yield "fp8", link("fp8")
        elif file := gguf(own, "q8_0") or gguf(other, "q8_0"):
            yield "q8_0", file
    if BITS[original] > 4:
        if file := gguf(own, "q4_0", is_trained=True):
            yield "q4_0", file
        elif file := gguf(own, "q4_k_m") or gguf(other, "q4_k_m"):
            yield "q4_k_m", file


def entry(page):
    account, name = page.split("/")
    own = copies(account, name)
    info = next((copy for copy in own if copy["id"] == page), None)
    if not info:
        sys.exit(f"{page} is not on Hugging Face")

    settings = config(page)
    text = text_part(settings)
    kind = text.get("model_type") or info.get("config", {}).get("model_type") or ""
    count = info.get("safetensors", {}).get("total")
    experts = first(
        text, "num_experts", "n_routed_experts", "num_local_experts", "moe_num_experts"
    )
    yield "name", our_name(name, count)
    yield "added", info["createdAt"][:10]
    yield "type", kind.removesuffix("_text")
    yield "parameters", number(count) if count else None
    yield "context", first(text, "max_position_embeddings", "model_max_length", "max_seq_len")
    yield "experts", experts if experts != 1 else None
    yield "layers", sorted(set(text.get("layer_types") or []))
    reads = modalities(settings)
    yield "input_modalities", reads if len(reads) > 1 else None
    files = [file["rfilename"] for file in info["siblings"]]
    yield "capabilities", list(capabilities(template(page, files)))
    yield "gated", "true" if info.get("gated") else None
    yield "support", "planned"
    found = dict(versions(name, own, copies(OTHER, name)))
    yield "versions", found
    yield "page", None if found else f"{HUB}/{page}/tree/{info['sha']}"


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1].count("/") != 1:
        sys.exit(__doc__)
    start = "  - "
    for key, value in entry(sys.argv[1]):
        if isinstance(value, dict) and value:
            print(f"{start}{key}:")
            for version, link in value.items():
                print(f"      {version}: {link}")
        elif value:
            value = f"[{', '.join(value)}]" if isinstance(value, list) else value
            print(f"{start}{key}: {value}")
            start = "    "
