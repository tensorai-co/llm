//! Chat templates. They are small programs in the language Jinja, which come with a
//! model and turn messages into one text.

use std::{borrow::Cow, collections::BTreeMap, fs, io, path::Path};

use jiff::ZonedDateTime;
use minijinja::{
    AutoEscape, Environment, ErrorKind, Output, State, UndefinedBehavior,
    syntax::SyntaxConfig,
    value::{Kwargs, Serde, Value, ValueKind},
};
use serde::Serialize as _;
use serde_json::{Value as Json, json};
use tokenizer::Tokenizer;

use super::{Content, Message, Role, Tool};
use crate::{Error, Result};

/// Values that the template of a model can use, by name
pub(crate) type Arguments = BTreeMap<String, Json>;

#[derive(Debug)]
pub(crate) struct Template {
    environment: Environment<'static>,
    /// Such as `bos_token`
    tokens: Vec<(String, String)>,
    source: String,
}

const NAME: &str = "chat";

/// For models that have none
const QWEN4: &str = include_str!("qwen4.jinja");
const MISTRAL: &str = include_str!("mistral.jinja");

/// What a template turns into text
pub(crate) struct Prompt<'a> {
    pub messages: &'a [Message],
    pub tools: &'a [Tool],
    pub arguments: &'a Arguments,
    pub style: ToolStyle,
}

/// How a template wants tools and calls
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ToolStyle {
    /// The arguments of a call as text, and not as an object
    pub text_arguments: bool,
    /// Tools without the outer `function`
    pub flat_tools: bool,
    /// Only one call in each message
    pub one_by_one: bool,
    /// The template leaves out the name of the function, so the ID has to say it, such as
    /// `functions.get_weather:0`
    pub named_ids: bool,
    /// The result of a tool as a list with one text. With a text, these templates would write
    /// each letter on its own.
    pub listed_results: bool,
}

impl Template {
    /// Reads the template of a model, if it has one.
    pub fn open(folder: &Path) -> Result<Option<Self>> {
        let config = read_json(folder, "tokenizer_config.json")?;
        let file = read(folder, "chat_template.jinja")?;
        let source = match file {
            Some(source) => Some(source),
            None => match source(&config["chat_template"]) {
                Some(source) => Some(source),
                // Older models with pictures or sound have it here.
                None => source(&read_json(folder, "chat_template.json")?["chat_template"]),
            },
        };
        let has = |name: &str| folder.join(name).exists();
        let source = match source {
            Some(source) => source,
            None if config["tokenizer_class"] == "Qwen4Tokenizer" => QWEN4.into(),
            // Older models from Mistral with other formats also have a `config.json`.
            None if has("params.json") && !has("config.json") => MISTRAL.into(),
            None => return Ok(None),
        };
        let mut tokens = named(&config);
        if tokens.is_empty() {
            tokens = named(&read_json(folder, "special_tokens_map.json")?);
        }
        Self::new(&source, tokens).map(Some)
    }

    fn new(source: &str, tokens: Vec<(String, String)>) -> Result<Self> {
        let mut environment = Environment::new();
        // The same settings as in Transformers
        let syntax = SyntaxConfig::builder()
            .trim_blocks(true)
            .lstrip_blocks(true)
            .build();
        environment.set_syntax(syntax.map_err(|error| problem(&error))?);
        environment.set_undefined_behavior(UndefinedBehavior::Lenient);
        environment.set_auto_escape_callback(|_| AutoEscape::None);
        environment.set_formatter(write);
        environment
            .set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        environment.add_test("iterable", is_iterable);
        environment.add_test("sequence", is_sequence);
        environment.add_filter("tojson", to_json);
        environment.add_function("raise_exception", raise);
        environment.add_function("strftime_now", now);
        environment.add_function("dict", dict);
        let source = without_generation(source);
        let added = environment.add_template_owned(NAME, source.clone());
        added.map_err(|error| problem(&error))?;
        Ok(Self {
            environment,
            tokens,
            source,
        })
    }

    /// Whether this word is anywhere in the template.
    pub fn mentions(&self, word: &str) -> bool {
        self.source.contains(word)
    }

    /// The prompt for the next answer. Nothing in the messages can become a control
    /// token.
    pub fn render(&self, prompt: &Prompt, tokenizer: &Tokenizer) -> Result<String> {
        let mut messages = one_by_one(prompt.messages, prompt.style.one_by_one);
        if prompt.style.named_ids {
            messages = with_named_ids(&messages).into();
        }
        self.fill(prompt, &messages, tokenizer).or_else(|error| {
            // Some templates refuse earlier answers without their reasoning. Many programs
            // do not send it, so it is empty then.
            let needs =
                |message: &Message| message.role == Role::Assistant && message.reasoning.is_none();
            if let Some(messages) = with_short_ids(&messages)
                && let Ok(text) = self.fill(prompt, &messages, tokenizer)
            {
                return Ok(text);
            }
            if !messages.iter().any(needs) {
                return Err(error);
            }
            let mut messages = messages.into_owned();
            for message in messages.iter_mut().filter(|message| needs(message)) {
                message.reasoning = Some(String::new());
            }
            self.fill(prompt, &messages, tokenizer).map_err(|_| error)
        })
    }

    fn fill(&self, prompt: &Prompt, messages: &[Message], tokenizer: &Tokenizer) -> Result<String> {
        let messages = messages
            .iter()
            .map(|message| fields(message, messages, prompt.style, tokenizer));
        let messages: Vec<Value> = messages.collect::<Result<_>>()?;

        let mut values: BTreeMap<&str, Value> = BTreeMap::new();
        for (name, token) in &self.tokens {
            values.insert(name, Value::from(token));
        }
        let tools = prompt.tools.iter().map(|tool| {
            let mut tool = tool.to_json();
            if prompt.style.flat_tools {
                tool = tool["function"].take();
            }
            escaped(&tool, tokenizer)
        });
        let tools: Vec<Json> = tools.collect();
        // Transformers sets these to `None`, and some templates ask for them.
        let is_empty = tools.is_empty();
        let tools = if is_empty {
            Value::from(())
        } else {
            Value::from(Serde(tools))
        };
        values.insert("tools", tools);
        values.insert("documents", Value::from(()));
        values.insert("add_generation_prompt", Value::from(true));
        for (name, value) in prompt.arguments {
            values.insert(name, Value::from(Serde(escaped(value, tokenizer))));
        }
        values.insert("messages", Value::from(messages));

        let template = self.environment.get_template(NAME);
        let text = template.and_then(|template| template.render(values));
        text.map_err(|error| problem(&error))
    }
}

/// Templates from Mistral refuse calls unless their IDs have nine letters and digits. Those of
/// this library and of other models are longer, so their ends are used. `None` without calls.
fn with_short_ids(messages: &[Message]) -> Option<Vec<Message>> {
    const SIZE: usize = 9;
    let short = |id: &mut String| {
        id.retain(|letter| letter.is_ascii_alphanumeric());
        id.drain(..id.len().saturating_sub(SIZE));
        *id = format!("{id:0>SIZE$}");
    };
    if messages.iter().all(|message| message.tool_calls.is_empty()) {
        return None;
    }
    let mut messages = messages.to_vec();
    for message in &mut messages {
        message
            .tool_calls
            .iter_mut()
            .for_each(|call| short(&mut call.id));
        message.tool_call_id.as_mut().map(short);
    }
    Some(messages)
}

/// IDs as Kimi writes them, with the number of the call in the whole chat. Its answers have no
/// other place for the name of the function.
fn with_named_ids(messages: &[Message]) -> Vec<Message> {
    let mut messages = messages.to_vec();
    let mut count = 0;
    let mut names: Vec<(String, String)> = Vec::new();
    for message in &mut messages {
        for call in &mut message.tool_calls {
            let name = format!("functions.{}:{count}", call.name);
            names.push((std::mem::replace(&mut call.id, name.clone()), name));
            count += 1;
        }
        if let Some(id) = &mut message.tool_call_id
            // Some apps use the same ID again, so the last one counts.
            && let Some((_, name)) = names.iter().rev().find(|(old, _)| old == id)
        {
            id.clone_from(name);
        }
    }
    messages
}

/// Some templates write only one call of each message. Then every call gets a message of its
/// own, with its result.
fn one_by_one(messages: &[Message], is_needed: bool) -> Cow<'_, [Message]> {
    if !is_needed || messages.iter().all(|message| message.tool_calls.len() < 2) {
        return messages.into();
    }
    let mut all = Vec::new();
    let mut rest = messages;
    while let Some((message, after)) = rest.split_first() {
        rest = after;
        if message.tool_calls.len() < 2 {
            all.push(message.clone());
            continue;
        }
        let count = rest
            .iter()
            .take_while(|result| result.role == Role::Tool)
            .count();
        let (results, after) = rest.split_at(count);
        rest = after;
        for (index, call) in message.tool_calls.iter().enumerate() {
            let mut single = Message::assistant("");
            if index == 0 {
                single.clone_from(message);
            }
            single.tool_calls = vec![call.clone()];
            all.push(single);
            let is_result = |result: &&Message| result.tool_call_id.as_ref() == Some(&call.id);
            all.extend(results.iter().filter(is_result).cloned());
        }
    }
    all.into()
}

/// A message as in Transformers
fn fields(
    message: &Message,
    all: &[Message],
    style: ToolStyle,
    tokenizer: &Tokenizer,
) -> Result<Value> {
    let safe = |text: &str| Value::from(&*tokenizer.escape(text));
    let mut fields = vec![
        ("role", Value::from(message.role.as_str())),
        ("content", content(message, style, tokenizer)),
    ];
    if let (Role::Assistant, Some(reasoning)) = (message.role, &message.reasoning) {
        // Models have different names for it.
        for name in ["reasoning_content", "reasoning", "thinking"] {
            fields.push((name, safe(reasoning)));
        }
    }
    if !message.tool_calls.is_empty() {
        let calls = message.tool_calls.iter().map(|call| {
            let arguments = if style.text_arguments {
                call.arguments.as_str().into()
            } else {
                match serde_json::from_str(&call.arguments) {
                    Ok(arguments @ Json::Object(_)) => arguments,
                    _ if call.arguments.trim().is_empty() => Json::Object(Default::default()),
                    _ => {
                        let message = format!(
                            "the arguments of the call `{}` are not a JSON object",
                            call.name
                        );
                        return Err(Error::Input(message));
                    }
                }
            };
            let function = json!({"name": call.name, "arguments": arguments});
            let call = json!({"id": call.id, "type": "function", "function": function});
            Ok(escaped(&call, tokenizer))
        });
        let calls: Vec<Json> = calls.collect::<Result<_>>()?;
        fields.push(("tool_calls", Value::from(Serde(calls))));
    }
    if message.role == Role::Tool {
        let id = message.tool_call_id.as_deref().unwrap_or_default();
        let mut calls = all.iter().flat_map(|message| &message.tool_calls);
        let Some(call) = calls.find(|call| call.id == id) else {
            let message = format!("there is a result for the call `{id}`, but no such call");
            return Err(Error::Input(message));
        };
        fields.push(("tool_call_id", safe(id)));
        fields.push(("name", safe(&call.name)));
    }
    Ok(Value::from_pairs(fields))
}

fn content(message: &Message, style: ToolStyle, tokenizer: &Tokenizer) -> Value {
    if message.images().next().is_none() {
        let text = Value::from(&*tokenizer.escape(&message.text()));
        let is_listed = style.listed_results && message.role == Role::Tool;
        return if is_listed { vec![text].into() } else { text };
    }
    let parts = message.content.iter().map(|part| match part {
        Content::Text(text) => json!({"type": "text", "text": tokenizer.escape(text)}),
        Content::Image(_) => json!({"type": "image"}),
    });
    Value::from(Serde(parts.collect::<Json>()))
}

/// Makes all text in a value safe.
fn escaped(value: &Json, tokenizer: &Tokenizer) -> Json {
    match value {
        Json::String(text) => tokenizer.escape(text).into(),
        Json::Array(values) => values.iter().map(|v| escaped(v, tokenizer)).collect(),
        Json::Object(values) => values
            .iter()
            .map(|(name, value)| {
                let name = tokenizer.escape(name).into_owned();
                (name, escaped(value, tokenizer))
            })
            .collect(),
        _ => value.clone(),
    }
}

fn problem(error: &minijinja::Error) -> Error {
    // `raise_exception` in a template has only a message.
    let message = match (error.kind(), error.detail()) {
        (ErrorKind::InvalidOperation, Some(detail)) => detail.to_owned(),
        _ => error.to_string(),
    };
    Error::Template(message)
}

/// A file of the model, if it is there
fn read(folder: &Path, name: &str) -> Result<Option<String>> {
    let path = folder.join(name);
    match fs::read_to_string(&path) {
        Ok(text) => Ok(Some(text)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(source) => Err(Error::Io { path, source }),
    }
}

pub(crate) fn read_json(folder: &Path, name: &str) -> Result<Json> {
    let Some(text) = read(folder, name)? else {
        return Ok(Json::Null);
    };
    serde_json::from_str(&text).map_err(|error| Error::Settings(format!("{name}: {error}")))
}

/// A template, or the main one in a list of templates with names
fn source(value: &Json) -> Option<String> {
    if let Some(source) = value.as_str() {
        return Some(source.to_owned());
    }
    let list = value.as_array()?;
    let main = list.iter().find(|entry| entry["name"] == "default")?;
    Some(main["template"].as_str()?.to_owned())
}

/// The special tokens that have a name
fn named(config: &Json) -> Vec<(String, String)> {
    let entries = config.as_object().into_iter().flatten();
    let tokens = entries.filter(|(name, _)| name.ends_with("_token"));
    let text = |token: &Json| {
        let text = token.as_str().or_else(|| token["content"].as_str())?;
        Some(text.to_owned())
    };
    tokens
        .filter_map(|(name, token)| Some((name.clone(), text(token)?)))
        .collect()
}

/// Some templates mark what the model wrote, for training. Only Transformers knows
/// `{% generation %}`, and it has no effect on the text.
fn without_generation(source: &str) -> String {
    let mut result = String::with_capacity(source.len());
    let mut rest = source;
    while let Some(start) = rest.find("{%") {
        let (before, tag) = rest.split_at(start + 2);
        result.push_str(before);
        let name = tag.trim_start_matches(['-', '+']).trim_start();
        let found = [("generation", "if true"), ("endgeneration", "endif")]
            .into_iter()
            .find_map(|(old, new)| Some((name.strip_prefix(old)?, new)))
            .filter(|(end, _)| {
                let end = end.trim_start().trim_start_matches(['-', '+']);
                end.starts_with("%}")
            });
        rest = tag;
        if let Some((end, new)) = found {
            result.push_str(&tag[..tag.len() - name.len()]);
            result.push_str(new);
            rest = end;
        }
    }
    result + rest
}

/// Writes values as Python does.
fn write(output: &mut Output, state: &mut State, value: &Value) -> Result<(), minijinja::Error> {
    let text = match value.kind() {
        ValueKind::None => "None",
        ValueKind::Bool if value.is_true() => "True",
        ValueKind::Bool => "False",
        _ => return minijinja::escape_formatter(output, state, value),
    };
    output.write_str(text).map_err(Into::into)
}

/// As in Python, `None` is not iterable.
fn is_iterable(value: &Value) -> bool {
    value.kind() == ValueKind::Undefined
        || is_sequence(value)
        || value.kind() == ValueKind::Iterable
}

/// As in Python, this also means text and objects.
fn is_sequence(value: &Value) -> bool {
    let kinds = [ValueKind::Seq, ValueKind::String, ValueKind::Map];
    kinds.contains(&value.kind())
}

fn raise(message: &str) -> Result<Value, minijinja::Error> {
    Err(minijinja::Error::new(
        ErrorKind::InvalidOperation,
        message.to_owned(),
    ))
}

/// The date or the time, in the time zone of this computer
fn now(format: &str) -> Result<String, minijinja::Error> {
    jiff::fmt::strtime::format(format, &ZonedDateTime::now()).map_err(invalid)
}

/// As in Python, this also takes a list of pairs.
fn dict(from: Option<Value>, more: Kwargs) -> Result<Value, minijinja::Error> {
    let is_list = |from: &&Value| matches!(from.kind(), ValueKind::Seq | ValueKind::Iterable);
    let Some(pairs) = from.as_ref().filter(is_list) else {
        return minijinja::functions::dict(from, more);
    };
    let pairs = pairs.try_iter()?.map(|pair| {
        let item = |at: usize| pair.get_item_by_index(at);
        Ok::<_, minijinja::Error>((item(0)?, item(1)?))
    });
    let pairs: Vec<_> = pairs.collect::<Result<_, _>>()?;
    minijinja::functions::dict(Some(Value::from_pairs(pairs)), more)
}

fn invalid(error: impl ToString) -> minijinja::Error {
    minijinja::Error::new(ErrorKind::InvalidOperation, error.to_string())
}

/// `tojson` with the same options and the same spaces as in Transformers
fn to_json(value: &Value, options: Kwargs) -> Result<String, minijinja::Error> {
    let indent: Option<usize> = options.get("indent")?;
    let separators: Option<Vec<String>> = options.get("separators")?;
    let is_ascii = options
        .get::<Option<bool>>("ensure_ascii")?
        .unwrap_or(false);
    let is_sorted = options.get::<Option<bool>>("sort_keys")?.unwrap_or(false);
    options.assert_all_used()?;
    let (comma, colon) = match separators.as_deref() {
        Some([comma, colon]) => (comma.clone(), colon.clone()),
        Some(_) => return Err(invalid("`separators` needs two texts")),
        None if indent.is_some() => (",".into(), ": ".into()),
        None => (", ".into(), ": ".into()),
    };
    let writer = JsonWriter {
        indent,
        comma,
        colon,
        is_ascii,
        is_sorted,
    };
    let value = value.serialize(serde_json::value::Serializer);
    let mut text = String::new();
    writer.write(&value.map_err(invalid)?, 0, &mut text);
    Ok(text)
}

struct JsonWriter {
    indent: Option<usize>,
    comma: String,
    colon: String,
    is_ascii: bool,
    is_sorted: bool,
}

impl JsonWriter {
    fn write(&self, value: &Json, depth: usize, out: &mut String) {
        match value {
            Json::Array(values) if !values.is_empty() => {
                out.push('[');
                for (index, value) in values.iter().enumerate() {
                    self.space(index > 0, depth + 1, out);
                    self.write(value, depth + 1, out);
                }
                self.space(false, depth, out);
                out.push(']');
            }
            Json::Object(values) if !values.is_empty() => {
                let mut values: Vec<_> = values.iter().collect();
                if self.is_sorted {
                    values.sort_by_key(|(name, _)| *name);
                }
                out.push('{');
                for (index, (name, value)) in values.into_iter().enumerate() {
                    self.space(index > 0, depth + 1, out);
                    self.text(name, out);
                    out.push_str(&self.colon);
                    self.write(value, depth + 1, out);
                }
                self.space(false, depth, out);
                out.push('}');
            }
            Json::String(text) => self.text(text, out),
            _ => out.push_str(&value.to_string()),
        }
    }

    fn space(&self, has_comma: bool, depth: usize, out: &mut String) {
        if has_comma {
            out.push_str(&self.comma);
        }
        if let Some(indent) = self.indent {
            out.push('\n');
            out.extend(std::iter::repeat_n(' ', indent * depth));
        }
    }

    fn text(&self, text: &str, out: &mut String) {
        let text = Json::from(text).to_string();
        if !self.is_ascii {
            out.push_str(&text);
            return;
        }
        for char in text.chars() {
            // The mark of `Tokenizer::escape` has to stay as it is.
            if char.is_ascii() || char == '\u{FDD0}' {
                out.push(char);
            } else {
                for unit in char.encode_utf16(&mut [0; 2]) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use minijinja::context;

    use super::*;
    use crate::chat::{ToolCall, ToolUse, testing};

    fn render(source: &str, values: Value) -> Result<String> {
        let template = Template::new(source, Vec::new())?;
        let text = template
            .environment
            .get_template(NAME)
            .unwrap()
            .render(values);
        text.map_err(|error| problem(&error))
    }

    #[test]
    fn writes_json_like_python() {
        let value: Json =
            serde_json::from_str(r#"{"b": [1, 2.5, "é\n"], "a": {}, "c": null}"#).unwrap();
        for (options, expected) in [
            ("", r#"{"b": [1, 2.5, "é\n"], "a": {}, "c": null}"#),
            (
                "(ensure_ascii=true, sort_keys=true)",
                r#"{"a": {}, "b": [1, 2.5, "\u00e9\n"], "c": null}"#,
            ),
            (
                "(separators=(',', ':'))",
                r#"{"b":[1,2.5,"é\n"],"a":{},"c":null}"#,
            ),
            (
                "(indent=2)",
                "{\n  \"b\": [\n    1,\n    2.5,\n    \"é\\n\"\n  ],\n  \"a\": {},\n  \"c\": null\n}",
            ),
        ] {
            let source = format!("{{{{ x | tojson{options} }}}}");
            let text = render(&source, context!(x => Value::from(Serde(&value))));
            assert_eq!(text.unwrap(), expected);
        }
    }

    #[test]
    fn writes_values_like_python() {
        let text = render("{{ true }} {{ none }} {{ missing }}{{ 1 }}", context!());
        assert_eq!(text.unwrap(), "True None 1");
        let source = "{{ none is iterable }} {{ [] is iterable }} {{ 'a' is sequence }}";
        assert_eq!(render(source, context!()).unwrap(), "False True True");
    }

    #[test]
    fn makes_a_dict_of_pairs() {
        let source =
            "{% set d = dict([('a', 1)] + [('b', 2)], c=3) %}{{ d.a }}{{ d['b'] }}{{ d.c }}";
        assert_eq!(render(source, context!()).unwrap(), "123");
        let source = "{% set d = dict({'a': 1}, b=2) %}{{ d.a }}{{ d.b }}{{ 'c' in d }}";
        assert_eq!(render(source, context!()).unwrap(), "12False");
    }

    #[test]
    fn leaves_out_marks_for_training() {
        let source = "a {%- generation -%} b {%- endgeneration %} c{% if generation %}d{% endif %}";
        assert_eq!(render(source, context!()).unwrap(), "ab c");
    }

    #[test]
    fn answers_can_have_no_reasoning() {
        let source = "{% for m in messages %}{% if m.role == 'assistant' and m.reasoning is not \
                      defined %}{{ raise_exception('no reasoning') }}{% endif %}\
                      {{ m.content }}[{{ m.reasoning }}]{% endfor %}";
        let template = Template::new(source, Vec::new()).unwrap();
        let messages = [Message::user("Hi"), Message::assistant("Hello")];
        let prompt = Prompt {
            messages: &messages,
            tools: &[],
            arguments: &Arguments::new(),
            style: ToolStyle::default(),
        };
        let text = template.render(&prompt, &testing::tokenizer(&[]));
        assert_eq!(text.unwrap(), "Hi[]Hello[]");
    }

    #[test]
    fn ids_of_calls_are_short_if_they_have_to() {
        let source = "{% for m in messages %}{% for c in m.tool_calls or [] %}\
                      {% if c.id|length != 9 %}{{ raise_exception('the ID') }}{% endif %}\
                      {{ c.id }} {% endfor %}{{ m.tool_call_id }} {{ m.name }}{% endfor %}";
        let template = Template::new(source, Vec::new()).unwrap();
        for (id, expected) in [
            ("call_0123456789abcdef", "789abcdef"),
            ("call_1", "0000call1"),
            ("abcdefghi", "abcdefghi"),
        ] {
            let mut call = Message::assistant("");
            call.tool_calls = vec![ToolCall::new(id, "look", "{}")];
            let prompt = Prompt {
                messages: &[call, Message::tool(id, "")],
                tools: &[],
                arguments: &Arguments::new(),
                style: ToolStyle::default(),
            };
            let text = template.render(&prompt, &testing::tokenizer(&[])).unwrap();
            assert_eq!(text.trim(), format!("{expected}  {expected} look"));
        }
    }

    /// Writes a chat with two calls and their results.
    fn with_calls(template: &Template, style: ToolStyle, arguments: &Arguments) -> String {
        let mut calls = Message::assistant("I look.");
        calls.reasoning = Some("Hm".into());
        calls.tool_calls = vec![
            ToolCall::new("call_1", "look", r#"{"x": 1}"#),
            ToolCall::new("call_2", "add", "{}"),
        ];
        let messages = [
            Message::user("Hi"),
            calls,
            Message::tool("call_2", "B"),
            Message::tool("call_1", "A"),
        ];
        let prompt = Prompt {
            messages: &messages,
            tools: &[Tool::new("look")],
            arguments,
            style,
        };
        template.render(&prompt, &testing::tokenizer(&[])).unwrap()
    }

    #[test]
    fn ids_of_calls_can_have_the_name() {
        let source = "{% for m in messages %}{% for c in m.tool_calls or [] %}{{ c.id }} \
                      {% endfor %}{{ m.tool_call_id }}{% endfor %}";
        let template = Template::new(source, Vec::new()).unwrap();
        let style = ToolStyle {
            named_ids: true,
            ..ToolStyle::default()
        };
        let text = with_calls(&template, style, &Arguments::new());
        let expected = "functions.look:0 functions.add:1 functions.add:1functions.look:0";
        assert_eq!(text, expected);
    }

    #[test]
    fn results_can_be_a_list() {
        let source = "{% for m in messages if m.role == 'tool' %}{% for part in m.content %}\
                      [{{ part }}]{% endfor %}{% endfor %}";
        let template = Template::new(source, Vec::new()).unwrap();
        let style = ToolStyle {
            listed_results: true,
            ..ToolStyle::default()
        };
        assert_eq!(with_calls(&template, style, &Arguments::new()), "[B][A]");
    }

    #[test]
    fn some_models_have_their_template_here() {
        let open = |files: &[(&str, &str)]| {
            let folder = tempfile::tempdir().unwrap();
            for (name, text) in files {
                fs::write(folder.path().join(name), text).unwrap();
            }
            Template::open(folder.path()).unwrap()
        };
        let low = Arguments::from([("reasoning_effort".to_owned(), json!("low"))]);

        let mistral = open(&[("params.json", "{}")]).unwrap();
        let text = with_calls(&mistral, ToolStyle::default(), &low);
        let (start, end) = text.split_once("[/AVAILABLE_TOOLS]").unwrap();
        assert!(start.starts_with("<s>[AVAILABLE_TOOLS][{"), "{start}");
        let expected = "[MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi\
                        [/INST][THINK]Hm[/THINK]I look.[TOOL_CALLS]look[ARGS]{\"x\": 1}[TOOL_CALLS]\
                        add[ARGS]{}</s>[TOOL_RESULTS]B[/TOOL_RESULTS][TOOL_RESULTS]A[/TOOL_RESULTS]";
        assert_eq!(end, expected);

        let qwen = open(&[(
            "tokenizer_config.json",
            r#"{"tokenizer_class": "Qwen4Tokenizer"}"#,
        )]);
        let text = with_calls(&qwen.unwrap(), ToolStyle::default(), &low);
        let start = "<|im_start|>system\nReasoning effort is set to low.\n\n# Tools";
        assert!(text.starts_with(start), "{text}");
        let call = "<tool_call>\n<function=look>\n<parameter=x>\n1\n</parameter>\n</function>";
        assert!(text.contains(call), "{text}");
        assert!(text.ends_with("<|im_start|>assistant\n<think>"), "{text}");

        let both = [("params.json", "{}"), ("config.json", "{}")];
        assert!(open(&both).is_none());
    }

    #[test]
    fn a_template_can_refuse() {
        let error = render("{{ raise_exception('No system messages') }}", context!());
        assert!(matches!(error, Err(Error::Template(message)) if message == "No system messages"));
    }

    /// See `tests/templates.py`.
    #[test]
    #[ignore = "needs the files of many models"]
    fn templates_are_the_same_as_in_transformers() {
        let read = |name| std::env::var(name).unwrap();
        let expected = fs::read_to_string(read("EXPECTED")).unwrap();
        let expected: Json = serde_json::from_str(&expected).unwrap();
        let (mut same, mut all, mut models) = (0, 0, 0);
        for (name, expected) in expected.as_object().unwrap() {
            let folder = Path::new(&read("MODELS")).join(name);
            let tokenizer = match Tokenizer::open(&folder) {
                Ok(tokenizer) => tokenizer,
                Err(error) => {
                    println!("{name}: {error}");
                    continue;
                }
            };
            let template = match Template::open(&folder) {
                Ok(template) => template.unwrap(),
                Err(error) => {
                    println!("{name}: {error}");
                    continue;
                }
            };
            models += 1;
            let kind = crate::models::kind(&folder).unwrap();
            let format = (kind.format)(&tokenizer);
            let tool_use = ToolUse::find(&template, &tokenizer, &*format);
            if let Some(prefix) = expected["prefix"].as_array() {
                let ours = &tokenizer.special_tokens().prefix;
                if !ours.iter().eq(prefix
                    .iter()
                    .filter_map(Json::as_u64)
                    .map(|id| id as u32)
                    .collect::<Vec<_>>()
                    .iter())
                {
                    println!("{name}: starts with {ours:?}, not {prefix:?}");
                }
            }
            for (index, chat) in expected["chats"].as_array().unwrap().iter().enumerate() {
                let messages = chat["messages"].as_array().unwrap().iter().map(message);
                let arguments = chat["arguments"]
                    .as_object()
                    .unwrap()
                    .clone()
                    .into_iter()
                    .collect();
                let tools = chat["tools"].as_array().into_iter().flatten().map(tool);
                let prompt = Prompt {
                    messages: &messages.collect::<Vec<_>>(),
                    tools: &tools.collect::<Vec<_>>(),
                    arguments: &arguments,
                    style: tool_use.map(|tools| tools.style).unwrap_or_default(),
                };
                let ours = template.render(&prompt, &tokenizer);
                let tokens = ours
                    .as_ref()
                    .ok()
                    .map(|text| tokenizer.encode_prompt(text).unwrap());
                let text = ours
                    .as_ref()
                    .map(|text| text.replace(['\u{FDD0}', '\u{FDD1}'], ""));
                all += 1;
                let is_same = match (chat["text"].as_str(), &text) {
                    (Some(expected), Ok(text)) => expected == text,
                    (None, Err(_)) => true,
                    _ => false,
                };
                let ids: Option<Vec<u32>> = serde_json::from_value(chat["tokens"].clone()).unwrap();
                let is_same_tokens = ids.is_none() || ids == tokens;
                if is_same && is_same_tokens {
                    same += 1;
                } else {
                    let what = if is_same { "tokens" } else { "text" };
                    println!(
                        "{name} {index} {what}\n  {:?}\n  {:?} {}",
                        text, chat["text"], chat["error"]
                    );
                }
            }
        }
        println!("{same} of {all} chats are the same, with {models} models");
        assert_eq!(same, all);
    }

    fn message(value: &Json) -> Message {
        let role = match value["role"].as_str().unwrap() {
            "system" => Role::System,
            "user" => Role::User,
            "tool" => Role::Tool,
            _ => Role::Assistant,
        };
        let mut message = Message::new(role, value["content"].as_str().unwrap());
        message.reasoning = value["reasoning"].as_str().map(Into::into);
        message.tool_call_id = value["tool_call_id"].as_str().map(Into::into);
        let calls = value["tool_calls"].as_array().into_iter().flatten();
        let calls = calls.map(|call| {
            let function = &call["function"];
            let arguments = match &function["arguments"] {
                Json::String(text) => text.clone(),
                arguments => arguments.to_string(),
            };
            let text = |value: &Json| value.as_str().unwrap().to_owned();
            ToolCall::new(text(&call["id"]), text(&function["name"]), arguments)
        });
        message.tool_calls = calls.collect();
        message
    }

    fn tool(value: &Json) -> Tool {
        let function = &value["function"];
        let mut tool = Tool::new(function["name"].as_str().unwrap());
        tool.description = function["description"].as_str().map(Into::into);
        tool.parameters(function["parameters"].clone())
    }
}
