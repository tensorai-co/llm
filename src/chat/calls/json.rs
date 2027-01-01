//! Calls in JSON: `{"name": "get_weather", "arguments": {"city": "Paris"}}`

use serde::Deserialize;
use serde_json::{Deserializer, Map, value::RawValue};

use super::Found;

#[derive(Deserialize)]
struct Call<'a> {
    #[serde(alias = "tool_name")]
    name: String,
    #[serde(borrow, default, alias = "parameters", alias = "args")]
    arguments: Option<&'a RawValue>,
}

/// One call, several after each other, or a list of them
pub(super) fn read(text: &str) -> Option<Vec<Found>> {
    let mut found = Vec::new();
    for value in Deserializer::from_str(text).into_iter::<&RawValue>() {
        let Ok(value) = value else {
            return damaged(text);
        };
        let value = value.get();
        let calls: Vec<Call> = if value.starts_with('[') {
            serde_json::from_str(value).ok()?
        } else {
            vec![serde_json::from_str(value).ok()?]
        };
        found.extend(calls.into_iter().map(|call| Found {
            name: call.name,
            arguments: arguments(call.arguments.map_or("{}", RawValue::get)),
        }));
    }
    (!found.is_empty()).then_some(found)
}

/// Some models write the arguments as a text with JSON inside.
fn arguments(json: &str) -> String {
    match serde_json::from_str::<String>(json) {
        Ok(text) => text,
        Err(_) if json == "null" => "{}".into(),
        Err(_) => json.into(),
    }
}

/// A single call that is not valid JSON. If its name can be read, the app gets the rest as it
/// is, because the model may correct it after an error.
fn damaged(text: &str) -> Option<Vec<Found>> {
    let after = |text: &'_ str, key: &str| {
        let rest = &text[text.find(key)? + key.len()..];
        Some(rest.trim_start().strip_prefix(':')?.trim_start().to_owned())
    };
    let rest = after(text, "\"name\"")?;
    let name = rest.strip_prefix('"')?.split('"').next()?;
    let arguments = after(text, "\"arguments\"").or_else(|| after(text, "\"parameters\""))?;
    // One brace too many or too few is the usual mistake.
    let mut values = Deserializer::from_str(&arguments).into_iter::<&RawValue>();
    let arguments = match values.next() {
        Some(Ok(value)) => value.get(),
        _ => {
            let arguments = arguments.trim_end();
            arguments.strip_suffix('}').unwrap_or(arguments)
        }
    };
    Some(vec![Found {
        name: name.to_owned(),
        arguments: arguments.to_owned(),
    }])
}

/// The name is the key: `[{"get_weather": {"city": "Paris"}}]`
pub(super) fn by_name(text: &str) -> Option<Vec<Found>> {
    let calls: Vec<Map<_, _>> = serde_json::from_str(text).ok()?;
    let calls = calls.into_iter().map(|call| {
        let mut call = call.into_iter();
        let (name, arguments) = call.next()?;
        let arguments = arguments.to_string();
        call.next().is_none().then_some(Found { name, arguments })
    });
    let calls: Vec<_> = calls.collect::<Option<_>>()?;
    (!calls.is_empty()).then_some(calls)
}

/// The name, something between, and only the arguments in JSON
pub(super) fn after_name(text: &str, between: &str, end: &str) -> Option<Vec<Found>> {
    let (name, arguments) = text.split_once(between)?;
    let arguments = arguments.trim();
    let arguments = arguments.strip_suffix(end).unwrap_or(arguments).trim();
    // Anything after the object is not a part of it, such as the end of the reasoning.
    let mut values = Deserializer::from_str(arguments).into_iter::<&RawValue>();
    let arguments = match values.next() {
        Some(Ok(value)) => value.get(),
        _ => arguments,
    };
    let name = name.trim();
    (!name.is_empty()).then(|| {
        vec![Found {
            name: name.to_owned(),
            arguments: if arguments.is_empty() {
                "{}"
            } else {
                arguments
            }
            .to_owned(),
        }]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn calls(text: &str) -> Vec<(String, String)> {
        let found = read(text).unwrap_or_default();
        let found = found.into_iter().map(|call| (call.name, call.arguments));
        found.collect()
    }

    #[test]
    fn reads_calls_as_they_are() {
        let one = |name: &str, arguments: &str| (name.to_owned(), arguments.to_owned());
        let a = one("a", r#"{"x": 1.50, "y": "é"}"#);
        for text in [
            r#"{"name": "a", "arguments": {"x": 1.50, "y": "é"}}"#,
            r#" [{"parameters": {"x": 1.50, "y": "é"}, "name": "a"}] "#,
            r#"{"name": "a", "arguments": "{\"x\": 1.50, \"y\": \"é\"}"}"#,
            // Damaged at the end
            r#"{"name": "a", "arguments": {"x": 1.50, "y": "é"}"#,
            r#"{"name": "a", "arguments": {"x": 1.50, "y": "é"}}}"#,
        ] {
            assert_eq!(calls(text), std::slice::from_ref(&a), "{text}");
        }
        let two = "{\"name\": \"b\"}\n{\"name\": \"c\", \"arguments\": null}";
        assert_eq!(calls(two), [one("b", "{}"), one("c", "{}")]);
        // The app gets what cannot be read.
        let wrong = r#"{"name": "a", "arguments": {x: 1}}"#;
        assert_eq!(calls(wrong), [one("a", "{x: 1}")]);
        for text in ["", "hello", "{}", "[]", r#"{"arguments": {}}"#, "[1]"] {
            assert_eq!(calls(text), [], "{text}");
        }
    }

    #[test]
    fn the_name_can_be_somewhere_else() {
        let found = by_name(r#"[{"a": {"x": 1}}, {"b": {}}]"#).unwrap();
        assert_eq!(found[0].arguments, r#"{"x":1}"#);
        assert_eq!(found[1].name, "b");
        assert!(by_name(r#"[{"a": {}, "b": {}}]"#).is_none());
        let found = after_name("a\n```json\n{\"x\": 1}\n```", "\n```json", "```").unwrap();
        assert_eq!(
            (&*found[0].name, &*found[0].arguments),
            ("a", r#"{"x": 1}"#)
        );
        assert!(after_name("hello", "[ARGS]", "").is_none());
    }
}
