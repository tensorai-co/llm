//! Calls with a tag for each argument: `<parameter=city>Paris</parameter>`

use serde_json::{Map, Value};

use super::{Found, python};
use crate::Tool;

/// How the tags look
pub(super) struct Tags {
    /// Before the name of an argument, and between it and the value
    pub key: [&'static str; 2],
    /// After the value
    pub end: &'static str,
}

/// The arguments in a call, after its name. `None` if there is something else.
pub(super) fn read(name: &str, mut text: &str, tags: &Tags, tools: &[Tool]) -> Option<Found> {
    let name = name.trim();
    if name.is_empty() {
        return None;
    }
    let tool = tools.iter().find(|tool| tool.name == name);
    let mut arguments = Map::new();
    let [start, between] = tags.key;
    while let Some(rest) = text.trim_start().strip_prefix(start) {
        let (key, rest) = rest.split_once(between)?;
        let (value, rest) = split(rest, tags);
        let schema = tool.and_then(|tool| tool.argument(key.trim()));
        arguments.insert(key.trim().to_owned(), typed(value, schema));
        text = rest;
    }
    text.trim().is_empty().then(|| Found::new(name, arguments))
}

/// Cuts after the value. It can contain the tag itself, so what follows has to fit. Some
/// models forget the tag.
fn split<'a>(text: &'a str, tags: &Tags) -> (&'a str, &'a str) {
    let is_next = |rest: &str| {
        let rest = rest.trim_start();
        rest.is_empty() || rest.starts_with(tags.key[0])
    };
    let mut ends = text.match_indices(tags.end);
    if let Some((at, end)) = ends.find(|(at, end)| is_next(&text[at + end.len()..])) {
        return (&text[..at], &text[at + end.len()..]);
    }
    text.split_at(text.find(tags.key[0]).unwrap_or(text.len()))
}

/// The value of an argument. In the text, `2` can be a number or a string, and only the schema
/// knows which.
fn typed(text: &str, schema: Option<&Value>) -> Value {
    if let Some(inner) = text.trim().strip_prefix("<![CDATA[")
        && let Some(inner) = inner.strip_suffix("]]>")
    {
        return inner.into();
    }
    // The line breaks next to the tags are not part of it.
    let text = text.strip_prefix('\n').unwrap_or(text);
    let text = text.strip_suffix('\n').unwrap_or(text);
    let kinds = schema.map(kinds).unwrap_or_default();
    if kinds.contains(&"string") {
        let is_null = kinds.contains(&"null") && matches!(text.trim(), "null" | "None");
        return if is_null { Value::Null } else { text.into() };
    }
    let value = serde_json::from_str(text).ok();
    let value = value.or_else(|| python::value(text));
    value.unwrap_or_else(|| text.into())
}

/// The types that a schema allows, if it says so
fn kinds(schema: &Value) -> Vec<&str> {
    let mut found = Vec::new();
    match &schema["type"] {
        Value::String(kind) => found.push(kind.as_str()),
        Value::Array(kinds) => found.extend(kinds.iter().filter_map(Value::as_str)),
        _ => {}
    }
    for name in ["anyOf", "oneOf"] {
        found.extend(
            schema[name]
                .as_array()
                .into_iter()
                .flatten()
                .flat_map(kinds),
        );
    }
    let values = schema["enum"].as_array().into_iter().flatten();
    if values.chain(schema.get("const")).any(Value::is_string) {
        found.push("string");
    }
    found
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const TAGS: Tags = Tags {
        key: ["<parameter=", ">"],
        end: "</parameter>",
    };

    fn arguments(text: &str, properties: Value) -> Option<String> {
        let schema = json!({"type": "object", "properties": properties});
        let tools = [Tool::new("a").parameters(schema)];
        read("a", text, &TAGS, &tools).map(|found| found.arguments)
    }

    #[test]
    fn the_schema_says_what_a_value_is() {
        for (kind, text, value) in [
            (json!({"type": "string"}), "2", json!("2")),
            (json!({"type": "integer"}), "2", json!(2)),
            (json!({"type": "boolean"}), "True", json!(true)),
            (json!({"type": ["string", "null"]}), "null", json!(null)),
            (
                json!({"anyOf": [{"type": "string"}, {"type": "integer"}]}),
                "2",
                json!("2"),
            ),
            (json!({"enum": ["1", "2"]}), "2", json!("2")),
            (json!({"type": "object"}), "{'a': [1]}", json!({"a": [1]})),
            (json!({"type": "integer"}), "many", json!("many")),
            (json!({}), "[1, 2]", json!([1, 2])),
            (json!({"type": "string"}), " a\n\nb ", json!(" a\n\nb ")),
        ] {
            let text = format!("\n<parameter=x>\n{text}\n</parameter>\n");
            let expected = json!({"x": value}).to_string();
            assert_eq!(arguments(&text, json!({"x": kind})), Some(expected));
        }
    }

    #[test]
    fn values_can_contain_tags() {
        let properties = json!({"x": {"type": "string"}, "y": {"type": "string"}});
        let read = |text| arguments(text, properties.clone());
        let text = "<parameter=x>\nIn </parameter> out\n</parameter>\n<parameter=y>b</parameter>";
        let expected = r#"{"x":"In </parameter> out","y":"b"}"#;
        assert_eq!(read(text).unwrap(), expected);
        // Without the tag at the end
        let text = "<parameter=x>a\n<parameter=y>\nb\n";
        assert_eq!(read(text).unwrap(), r#"{"x":"a","y":"b"}"#);
        assert_eq!(read("").unwrap(), "{}");
        assert_eq!(read("hello"), None);
    }
}
