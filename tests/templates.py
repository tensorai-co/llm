"""Fills in the chat templates of many models with Transformers, to compare them with llm.

    python tests/templates.py MODELS > expected.json
    MODELS=... EXPECTED=expected.json cargo test --release --lib templates -- --ignored

MODELS has one folder for each model. The files with weights are not needed.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from tokenizers import AddedToken, Tokenizer
from transformers import AutoTokenizer
from transformers.utils.chat_template_utils import render_jinja_template


def user(text):
    return {"role": "user", "content": text}


def system(text):
    return {"role": "system", "content": text}


def model(text, reasoning=None):
    message = {"role": "assistant", "content": text}
    if reasoning is not None:
        message |= dict.fromkeys(["reasoning_content", "reasoning", "thinking"], reasoning)
    return message


SPACES = "  Two  spaces, a tab\tand\n\nline breaks. \n"
OTHERS = "Grüße, 你好, مرحبا, नमस्ते, 👩‍👩‍👧, 'quotes' & \"more\" {{ x }} {% if %} \\n"
CHATS = [
    ([user("Why is the sky blue?")], {}),
    ([system("Answer in one sentence."), user("Why is the sky blue?")], {}),
    ([system("Be kind."), user("Hi!"), model("Hello!"), user("Who are you?")], {}),
    ([user("Hi!"), model("Hello!"), user("1 + 1?"), model("2"), user("And 2 + 2?")], {}),
    ([user("1 + 1?"), model("2", "One and one is two."), user("And 2 + 2?")], {}),
    ([user("1 + 1?"), model("2", "One and one is two.")], {}),
    ([user("1 + 1?"), model("", "One and")], {}),
    ([system(SPACES), user(SPACES), model(SPACES), user(OTHERS)], {}),
    ([system(OTHERS), user(OTHERS), model(OTHERS), user("")], {}),
    ([user("Hi!"), user("Are you there?")], {}),
    ([user("Hi!"), system("Be kind."), user("Are you there?")], {}),
    ([system("Be kind.")], {}),
    ([user("Hi!"), model("Hello!"), user("1 + 1?")], {"enable_thinking": False}),
    ([system("Be kind."), user("1 + 1?")], {"enable_thinking": True}),
    ([user("Hi!"), model("Hello!"), user("1 + 1?")], {"thinking": True}),
    ([system("Be kind."), user("1 + 1?")], {"reasoning_effort": "high"}),
    ([user("1 + 1?")], {"reasoning_effort": "low", "enable_thinking": False}),
]


def call(id, name, **arguments):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": arguments}}


def tool(name, description, **properties):
    parameters = {"type": "object", "properties": properties, "required": list(properties)[:1]}
    function = {"name": name, "description": description, "parameters": parameters}
    return {"type": "function", "function": function}


def result(id, name, text):
    return {"role": "tool", "content": text, "tool_call_id": id, "name": name}


TOOLS = [
    tool("get_weather", "The weather\nin a <city>", city={"type": "string", "description": "Grüße"}),
    tool("add", "a + b", a={"type": "number"}, b={"type": "number", "enum": [1, 2.5]}),
]
WEATHER = call("call_0001", "get_weather", city="Nürnberg & 'Fürth'")
SUM = call("call_0002", "add", a=1, b=2.5)
AGAIN = call("call_0003", "add", a=-3, b=1)
TOOL_CHATS = [
    [user("Is it warm?")],
    [system(OTHERS), user("Is it warm?")],
    [user("Is it warm?"), model("") | {"tool_calls": [WEATHER]}, result("call_0001", "get_weather", "24 °C\n<b>")],
    [system("Be kind."), user("Is it warm?"),
     model("I look.", "The city is known.") | {"tool_calls": [WEATHER]},
     result("call_0001", "get_weather", OTHERS), model("It is."), user("Thanks!")],
    [user("Both?"), model("") | {"tool_calls": [WEATHER, SUM]},
     result("call_0001", "get_weather", "24"), result("call_0002", "add", '{"sum": 3.5}'),
     model("") | {"tool_calls": [AGAIN]}, result("call_0003", "add", "-2")],
]


def adapt(name, messages, tools):
    """The same chat in the way that a template wants it"""
    messages, tools = json.loads(json.dumps([messages, tools]))
    if name.startswith(("gpt-oss", "gigachat3.1")):
        split = []
        for message in messages:
            calls = message.get("tool_calls", [])
            if len(calls) < 2:
                split.append(message)
                continue
            split += [(message if i == 0 else model("")) | {"tool_calls": [c]} for i, c in enumerate(calls)]
        # Each result directly after its call
        results = {m["tool_call_id"]: m for m in split if m["role"] == "tool"}
        messages = []
        for message in split:
            if message["role"] != "tool":
                messages += [message, *(results[c["id"]] for c in message.get("tool_calls", []))]
    if name.startswith(("kanana1.5", "apertus_8b")):
        for c in (c for message in messages for c in message.get("tool_calls", [])):
            arguments = c["function"]["arguments"]
            c["function"]["arguments"] = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
    if name.startswith("tri"):
        for message in messages:
            if message["role"] == "tool":
                message["content"] = [message["content"]]
    if name.startswith("k2-horizon"):
        # It refuses answers without reasoning.
        for message in messages:
            if message["role"] == "assistant":
                message.setdefault("reasoning_content", "")
    if name.startswith("apertus_8b"):
        tools = tools and [tool["function"] for tool in tools]
    return messages, tools


def template(folder):
    """The same file as in Transformers, for tokenizers that it cannot open"""
    config = folder / "tokenizer_config.json"
    config = json.loads(config.read_text()) if config.exists() else {}
    text = lambda token: token["content"] if isinstance(token, dict) else token
    tokens = {k: text(v) for k, v in config.items() if k.endswith("_token") and isinstance(v, (str, dict))}
    file = folder / "chat_template.jinja"
    if file.exists():
        return file.read_text(), tokens
    found = config.get("chat_template")
    if isinstance(found, list):
        found = next((entry["template"] for entry in found if entry["name"] == "default"), None)
    file = folder / "chat_template.json"
    if not found and file.exists():
        found = json.loads(file.read_text())["chat_template"]
    return found, tokens


def published(folder):
    """The tokenizer as it was published. Transformers changes some of them."""
    if not (folder / "tokenizer.json").exists():
        return None
    tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
    known = {token.content for token in tokenizer.get_added_tokens_decoder().values()}
    config = folder / "tokenizer_config.json"
    others = json.loads(config.read_text()).get("added_tokens_decoder") if config.exists() else None
    for _, token in sorted((others or {}).items(), key=lambda item: int(item[0])):
        if token["content"] not in known:
            added = AddedToken(token["content"], special=token["special"], normalized=False)
            tokenizer.add_tokens([added])
    return tokenizer


def fill(folder):
    source, tokens = template(folder)
    if not source:
        return None
    try:
        tokenizer = AutoTokenizer.from_pretrained(folder, trust_remote_code=False)
        assert isinstance(tokenizer.chat_template, str)
    except Exception as error:
        print(f"{folder.name}: {repr(error).splitlines()[0][:100]}", file=sys.stderr)
        tokenizer = None
    file = published(folder)
    results = []
    chats = [(messages, None, arguments) for messages, arguments in CHATS]
    chats += [(messages, TOOLS, {}) for messages in TOOL_CHATS]
    for messages, tools, arguments in chats:
        result = {"messages": messages, "arguments": arguments, "text": None, "tokens": None}
        result["tools"] = tools
        try:
            messages, tools = adapt(folder.name, messages, tools)
            options = {"add_generation_prompt": True, "tools": tools, **arguments}
            if tokenizer:
                result["text"] = tokenizer.apply_chat_template(messages, tokenize=False, **options)
            else:
                texts, _ = render_jinja_template([messages], chat_template=source, **options, **tokens)
                result["text"] = texts[0]
            if file:
                result["tokens"] = file.encode(result["text"], add_special_tokens=False).ids
        except Exception as error:
            result["error"] = f"{type(error).__name__}: {error}"[:200]
        results.append(result)
    prefix = None
    if tokenizer:
        prefix = tokenizer("a")["input_ids"][: -len(tokenizer("a", add_special_tokens=False)["input_ids"])]
    return {"prefix": prefix, "chats": results}


if __name__ == "__main__":
    folders = [folder for folder in sorted(Path(sys.argv[1]).iterdir()) if folder.is_dir()]
    with ProcessPoolExecutor(8) as pool:
        results = dict(zip([folder.name for folder in folders], pool.map(fill, folders)))
    json.dump({name: result for name, result in results.items() if result}, sys.stdout, ensure_ascii=False)
