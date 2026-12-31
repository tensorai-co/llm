//! Calls in Gemma 4: `call:get_weather{city:<|"|>Paris<|"|>,days:2}`

use serde_json::{Map, Value};

use super::Found;

/// Around every text. It is a token of its own, so nothing inside has to be escaped.
pub(super) const QUOTE: &str = "<|\"|>";

pub(super) fn read(text: &str) -> Option<Vec<Found>> {
    let text = text.trim().strip_prefix("call:")?;
    let (name, rest) = text.split_at(text.find('{')?);
    let mut rest = rest;
    let Value::Object(arguments) = value(&mut rest)? else {
        return None;
    };
    let is_whole = rest.trim().is_empty() && !name.trim().is_empty();
    is_whole.then(|| vec![Found::new(name.trim(), arguments)])
}

fn value(text: &mut &str) -> Option<Value> {
    *text = text.trim_start();
    if let Some(inner) = text.strip_prefix(QUOTE) {
        let (inner, rest) = inner.split_once(QUOTE)?;
        *text = rest;
        return Some(inner.into());
    }
    if let Some(rest) = text.strip_prefix('[') {
        *text = rest;
        let mut values = Vec::new();
        while !is_end(text, ']')? {
            values.push(value(text)?);
        }
        return Some(values.into());
    }
    if let Some(rest) = text.strip_prefix('{') {
        *text = rest;
        let mut values = Map::new();
        while !is_end(text, '}')? {
            let key = match text.strip_prefix(QUOTE) {
                Some(inner) => {
                    let (key, rest) = inner.split_once(QUOTE)?;
                    *text = rest.trim_start().strip_prefix(':')?;
                    key
                }
                None => {
                    let (key, rest) = text.split_once(':')?;
                    *text = rest;
                    key.trim()
                }
            };
            let value = value(text)?;
            values.insert(key.to_owned(), value);
        }
        return Some(values.into());
    }
    let end = text.find([',', '}', ']']).unwrap_or(text.len());
    let (word, rest) = text.split_at(end);
    *text = rest;
    let word = word.trim();
    // It should be a number, `true`, `false` or `null`.
    Some(serde_json::from_str(word).unwrap_or_else(|_| word.into()))
}

/// Skips the comma before the next value, or the end of a list.
fn is_end(text: &mut &str, end: char) -> Option<bool> {
    *text = text.trim_start();
    if let Some(rest) = text.strip_prefix(',') {
        *text = rest.trim_start();
    }
    if text.is_empty() {
        return None;
    }
    let rest = text.strip_prefix(end);
    *text = rest.unwrap_or(text);
    Some(rest.is_some())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_calls() {
        let text =
            "call:a{x:<|\"|>It's {1, 2}<|\"|>,y:[1,-2.5,null],z:{k:true,<|\"|>l m<|\"|>:{}}}";
        let found = read(text).unwrap();
        assert_eq!(found[0].name, "a");
        let expected = r#"{"x":"It's {1, 2}","y":[1,-2.5,null],"z":{"k":true,"l m":{}}}"#;
        assert_eq!(found[0].arguments, expected);
        assert_eq!(read("call:b.c{}").unwrap()[0].arguments, "{}");
        for wrong in [
            "",
            "hello",
            "call:a",
            "call:a{",
            "call:a{x:<|\"|>1}",
            "call:{}",
        ] {
            assert!(read(wrong).is_none(), "{wrong}");
        }
    }
}
