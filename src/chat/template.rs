//! Chat templates. They are small programs in the language Jinja, which come with a
//! model and turn messages into one text.

use std::{collections::BTreeMap, fs, io, path::Path};

use jiff::ZonedDateTime;
use minijinja::{
    AutoEscape, Environment, ErrorKind, Output, State, UndefinedBehavior,
    syntax::SyntaxConfig,
    value::{Kwargs, Serde, Value, ValueKind},
};
use serde::Serialize as _;
use serde_json::Value as Json;
use tokenizer::Tokenizer;

use super::{Message, Role};
use crate::{Error, Result};

/// Values that the template of a model can use, by name
pub(crate) type Arguments = BTreeMap<String, Json>;

#[derive(Debug)]
pub(crate) struct Template {
    environment: Environment<'static>,
    /// Such as `bos_token`
    tokens: Vec<(String, String)>,
}

const NAME: &str = "chat";

impl Template {
    /// Reads the template of a model, if it has one.
    pub fn open(folder: &Path) -> Result<Option<Self>> {
        let config = json(folder, "tokenizer_config.json")?;
        let file = read(folder, "chat_template.jinja")?;
        let source = match file {
            Some(source) => Some(source),
            None => match source(&config["chat_template"]) {
                Some(source) => Some(source),
                // Older models with pictures or sound have it here.
                None => source(&json(folder, "chat_template.json")?["chat_template"]),
            },
        };
        let Some(source) = source else {
            return Ok(None);
        };
        let mut tokens = named(&config);
        if tokens.is_empty() {
            tokens = named(&json(folder, "special_tokens_map.json")?);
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
        let source = without_generation(source);
        let added = environment.add_template_owned(NAME, source);
        added.map_err(|error| problem(&error))?;
        Ok(Self {
            environment,
            tokens,
        })
    }

    /// The prompt for the next answer. Nothing in the messages can become a control
    /// token.
    pub fn render(
        &self,
        messages: &[Message],
        arguments: &Arguments,
        tokenizer: &Tokenizer,
    ) -> Result<String> {
        let safe = |text: &str| Value::from(&*tokenizer.escape(text));
        let messages = messages.iter().map(|message| {
            let mut fields = vec![
                ("role", Value::from(message.role.as_str())),
                ("content", safe(&message.text)),
            ];
            if let (Role::Assistant, Some(reasoning)) = (message.role, &message.reasoning) {
                // Models have different names for it.
                for name in ["reasoning_content", "reasoning", "thinking"] {
                    fields.push((name, safe(reasoning)));
                }
            }
            Value::from_pairs(fields)
        });
        let messages: Vec<Value> = messages.collect();

        let mut values: BTreeMap<&str, Value> = BTreeMap::new();
        for (name, token) in &self.tokens {
            values.insert(name, Value::from(token));
        }
        // Transformers sets these to `None`, and some templates ask for them.
        values.insert("tools", Value::from(()));
        values.insert("documents", Value::from(()));
        values.insert("add_generation_prompt", Value::from(true));
        for (name, value) in arguments {
            values.insert(name, Value::from(Serde(escaped(value, tokenizer))));
        }
        values.insert("messages", Value::from(messages));

        let template = self.environment.get_template(NAME);
        let text = template.and_then(|template| template.render(values));
        text.map_err(|error| problem(&error))
    }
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

pub(crate) fn json(folder: &Path, name: &str) -> Result<Json> {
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
            if char.is_ascii() {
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
    fn leaves_out_marks_for_training() {
        let source = "a {%- generation -%} b {%- endgeneration %} c{% if generation %}d{% endif %}";
        assert_eq!(render(source, context!()).unwrap(), "ab c");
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
                let ours = template.render(&messages.collect::<Vec<_>>(), &arguments, &tokenizer);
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
            _ => Role::Assistant,
        };
        let mut message = Message::new(role, value["content"].as_str().unwrap());
        message.reasoning = value["reasoning"].as_str().map(Into::into);
        message
    }
}
