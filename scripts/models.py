"""Writes models.json: every model that was compared, with all of its versions.

    python scripts/models.py

The names and the addresses are from docs/publishers. Run this after something changed there.
It asks Hugging Face only about versions that are not in models.json yet: each address is an
exact version, so nothing about it can change.
"""

import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).parent.parent
SITE = "https://huggingface.co"
ORIGINAL, FILE = rf"{SITE}/([^/]+/[^/]+)/tree/(\w{{40}})", rf"{SITE}/([^/]+/[^/]+)/blob/(\w{{40}})/(.+)"

# Older models, which are not in docs/publishers
OLDER = {
    "deepseek-r1-distill-llama:8b": ("DeepSeek", "2025-01-20", {
        "bf16": "deepseek-ai/DeepSeek-R1-Distill-Llama-8B/tree/6a6f4aa4197940add57724a7707d069478df56b1",
        "q8_0": "unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF/blob/615f8936e16dfde29dcc00be71145d4d5ce8ed53/DeepSeek-R1-Distill-Llama-8B-Q8_0.gguf",
        "q4_k_m": "unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF/blob/615f8936e16dfde29dcc00be71145d4d5ce8ed53/DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf",
    }),
    "smollm2:1.7b": ("Hugging Face", "2024-10-31", {
        "bf16": "HuggingFaceTB/SmolLM2-1.7B-Instruct/tree/31b70e2e869a7173562077fd711b654946d38674",
        "q8_0": "unsloth/SmolLM2-1.7B-Instruct-GGUF/blob/e933f1cdf73cc87cb67915bf5dd6ea81d36080ca/SmolLM2-1.7B-Instruct-Q8_0.gguf",
        "q4_k_m": "HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF/blob/2d4a76a30b4af41ecd395c35725ac11688d4cfe4/smollm2-1.7b-instruct-q4_k_m.gguf",
    }),
    "qwen2.5:1.5b": ("Alibaba", "2024-09-17", {
        "bf16": "Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
        "q8_0": "Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q8_0.gguf",
        "q4_k_m": "Qwen/Qwen2.5-1.5B-Instruct-GGUF/blob/91cad51170dc346986eccefdc2dd33a9da36ead9/qwen2.5-1.5b-instruct-q4_k_m.gguf",
    }),
}


# What the publishers' models can do, but not in `llm` yet
NOT_YET = {
    # Their templates leave out earlier calls or the results. For Motif 2, it leaves out the tools
    # if a chat has no system message.
    "tools": ["falcon-h1:*", "falcon-h1-deep:*", "granite3.2:*", "granite3.3:*", "motif2:*",
              "smollm3:*", "yandexgpt5-lite:*"],
    # They work with text so far.
    "image": ["gemma3n:*", "apertus-v1.5:*", "inkling2-mini:*", "muse-glimmer:*",
              "muse-glimmer1.5:*", "nemochonk*:*"],
}
READS = ["text", "image"]
# These work with every model, because the engine does them.
ALWAYS = ["structured_outputs"]

OLDER_CAN = {"deepseek-r1-distill-llama:8b": ["reasoning"], "qwen2.5:1.5b": ["tools"]}


def get(path):
    request = urllib.request.Request(SITE + path, headers={"User-Agent": "llm-models"})
    with urllib.request.urlopen(request, timeout=60) as reply:
        return json.load(reply)


def sizes(name, commit):
    tree = get(f"/api/models/{name}/tree/{commit}?recursive=true&limit=1000")
    return {file["path"]: file["size"] for file in tree if file["type"] == "file"}


def describe(version, address, sees):
    """The size of a version, and about how much memory it needs. `sees` is whether it reads
    pictures. GGUF files have the part for them in another file."""
    if match := re.fullmatch(FILE, address):
        name, commit, file = match.groups()
        files = sizes(name, commit)
        start = re.fullmatch(r"(.+-)\d{5}(-of-\d{5}\.gguf)", file)
        parts = [f for f in files if start and f.startswith(start[1]) and f.endswith(start[2])]
        download = sum(files[part] for part in parts or [file])
        # `nn` has the codes in whole or half bytes, so those with 5 or 6 bits get larger. Models
        # in 4 bits have many of them. On a GPU, they needed 1.0 to 1.45 times their size.
        larger = {"q8_0": 1.05, "q4_0": 1.4, "q4_k_m": 1.4}[version]
        facts = {"download": download, "memory": round(download * larger)}
        if sees:
            seeing = sorted(file for file in files if "mmproj" in file.lower())
            best = [file for file in seeing if "BF16" in file] or seeing
            size = files[best[0]]
            facts = {"pictures": best[0]} | {key: value + size for key, value in facts.items()}
        return facts
    name, commit = re.fullmatch(ORIGINAL, address).groups()
    files = sizes(name, commit)
    # Mistral's own format has other names.
    start = "consolidated" if "params.json" in files and "config.json" not in files else "model"
    weights = {f"{start}.safetensors"}
    if not weights <= files.keys():
        index = get(f"/{name}/resolve/{commit}/{start}.safetensors.index.json")
        weights = set(index["weight_map"].values())
    download = sum(files[file] for file in weights)
    # `llm` calculates in BF16, so weights in F32 need half of their size.
    page = get(f"/api/models/{name}/revision/{commit}")
    halved = 2 * page.get("safetensors", {"parameters": {}})["parameters"].get("F32", 0)
    return {"download": download, "memory": download - halved}


# Pages with the settings and the tokenizer, for models with only GGUF files
SETTINGS = {}


def without_gguf():
    """The kinds of models whose GGUF files `llm` cannot read"""
    code = "\n".join(path.read_text() for path in (ROOT / "src/models").glob("*/mod.rs"))
    kinds = re.findall(r'model_type: "(\w+)",.*?\n    gguf: (\w+)', code, re.S)
    return {kind for kind, gguf in kinds if gguf == "None"}


def models():
    """The compared models from the lists of publishers. A test checks that they were."""
    unreadable = without_gguf()
    for file in sorted((ROOT / "docs/publishers").glob("*.yaml")):
        head, *entries = re.split(r"\n(?=  - name: )", file.read_text())
        publisher = re.search(r"^publisher: (.+)$", head, re.M)[1]
        for entry in entries:
            versions = dict(re.findall(rf"^      (\w+): ({SITE}/\S+)$", entry, re.M))
            if re.search(r"^    support: compared$", entry, re.M):
                if settings := re.search(r"^    settings: (\S+)$", entry, re.M):
                    SETTINGS[re.search(r"name: (\S+)", entry)[1]] = settings[1]
                name = re.search(r"name: (\S+)", entry)[1]
                added = re.search(r"added: (\S+)", entry)[1]
                if re.search(r"type: (\S+)", entry)[1] in unreadable:
                    versions = {v: page for v, page in versions.items() if "/tree/" in page}
                yield name, publisher, added, versions
    for name, (publisher, added, versions) in OLDER.items():
        yield name, publisher, added, {v: f"{SITE}/{path}" for v, path in versions.items()}


def abilities():
    """What each model reads and can do in `llm`, by its name"""
    found = {name: (["text"], can) for name, can in OLDER_CAN.items()}
    for file in (ROOT / "docs/publishers").glob("*.yaml"):
        for entry in re.split(r"\n(?=  - name: )", file.read_text())[1:]:
            name = re.search(r"name: (\S+)", entry)[1]
            facts = dict(re.findall(r"^    (\w+): \[(.+)\]$", entry, re.M))
            reads = facts.get("input_modalities", "text").split(", ")
            can = facts.get("capabilities", "")
            can = [word for word in can.split(", ") if word]
            can = [word for word in can if not any(fnmatch(name, no) for no in NOT_YET.get(word, []))]
            not_yet = [word for word, names in NOT_YET.items() if any(fnmatch(name, no) for no in names)]
            found[name] = [word for word in reads if word in READS and word not in not_yet], can
    return found


def is_instruct(model):
    """Whether it can chat. Base models only continue a text, but some have a template, too."""
    name, *_, versions = model
    page = SETTINGS.get(name) or next(iter(versions.values()))
    original, commit = re.fullmatch(ORIGINAL, page).groups()
    if "base" in re.split("[-:]", name):
        return False
    files = sizes(original, commit)
    # Mistral's own format has no template.
    if any(Path(file).name.startswith("chat_template") or file == "tekken.json" for file in files):
        return True
    return "chat_template" in get(f"/{original}/resolve/{commit}/tokenizer_config.json")


def known():
    """What models.json says already: the facts of each version, and what can chat."""
    facts, chats = {}, {}
    for model in json.loads((ROOT / "models.json").read_text()):
        for row in model["versions"]:
            name = row["version"], row["address"]
            facts[name] = {key: row[key] for key in ("pictures", "download", "memory") if key in row}
        chats[model["name"], model["versions"][0]["address"]] = "base" not in model
    return facts, chats


if __name__ == "__main__":
    found = sorted(models(), key=lambda model: (model[2], model[0]), reverse=True)
    facts, chats = known()
    with ThreadPoolExecutor(4) as pool:
        first = lambda model: (model[0], next(iter(model[3].values())))
        ask = lambda model: chats[first(model)] if first(model) in chats else is_instruct(model)
        instruct = list(pool.map(ask, found))
    base = [model[0] for model, chat in zip(found, instruct) if not chat]
    print("base models:", *base)
    able = abilities()
    pairs, seeing = [], set()
    for name, *_, versions in found:
        pairs += versions.items()
        if "image" in able.get(name, (["text"], []))[0]:
            seeing |= {pair for pair in versions.items() if re.fullmatch(FILE, pair[1])}
    new = [pair for pair in pairs if pair not in facts or (pair in seeing) != ("pictures" in facts[pair])]
    with ThreadPoolExecutor(4) as pool:
        facts |= zip(new, pool.map(lambda pair: describe(*pair, pair in seeing), new))
    lines = []
    for name, publisher, added, versions in found:
        head = {"name": name, "publisher": publisher, "added": added}
        reads, can = able.get(name, (["text"], []))
        head |= {"base": True} if name in base else {}
        head |= {"input_modalities": reads} if len(reads) > 1 else {}
        head |= {"capabilities": can + ALWAYS} if can + ALWAYS else {}
        head |= {"settings": SETTINGS[name]} if name in SETTINGS else {}
        head = json.dumps(head)
        rows = ({"version": v, "address": a, **facts[v, a]} for v, a in versions.items())
        rows = ",\n".join("    " + json.dumps(row) for row in rows)
        lines.append(f'  {head[:-1]}, "versions": [\n{rows}\n  ]}}')
    text = "[\n" + ",\n".join(lines) + "\n]\n"
    (ROOT / "models.json").write_text(text)
    print(len(found), "models,", len(pairs), "versions")
