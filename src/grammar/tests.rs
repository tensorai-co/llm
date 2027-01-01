use std::sync::Arc;

use serde_json::{Value, json};

use super::{
    Grammar, Nodes, Style, Values, Vocabulary, compile,
    state::{DEAD, Machine},
};

fn machine(schema: &Value, style: &Style, values: Option<&Values>) -> Machine {
    let mut nodes = Nodes::default();
    let root = compile(&mut nodes, schema, style, values).unwrap();
    Machine::new(nodes, root)
}

fn fits(machine: &mut Machine, text: &str) -> bool {
    let state = machine.follow(machine.start(), text.as_bytes());
    state != DEAD && machine.can_end(state)
}

/// Checks texts that fit, and others that don't.
#[track_caller]
fn check(schema: Value, right: &[&str], wrong: &[&str]) {
    let mut machine = machine(&schema, &Style::Json, None);
    for text in right {
        assert!(fits(&mut machine, text), "{text} should fit to {schema}");
    }
    for text in wrong {
        assert!(
            !fits(&mut machine, text),
            "{text} should not fit to {schema}"
        );
    }
}

#[test]
fn checks_simple_types() {
    let all = [
        "null", "true", "false", "0", "-12", "1.5", "1e3", r#""a""#, "[]", "{}",
    ];
    check(json!({}), &all, &["nul", "01", "1.", "a", "", "[", "'a'"]);
    check(json!(true), &all, &[]);
    check(json!({"type": "null"}), &all[..1], &all[1..]);
    check(json!({"type": "boolean"}), &all[1..3], &all[3..]);
    check(json!({"type": "integer"}), &all[3..5], &all[5..]);
    check(json!({"type": "number"}), &all[3..7], &all[7..]);
    check(
        json!({"type": ["string", "null"]}),
        &[r#""a""#, "null"],
        &all[1..7],
    );
}

#[test]
fn checks_texts() {
    let right = [r#""""#, r#""é北😀""#, r#""\n\"\\\/\u00e9\ud83d\ude00""#];
    let wrong = [
        r#"""#,
        "\"\n\"",
        r#""\x""#,
        r#""\ud83d""#,
        r#""\ude00""#,
        r#""\u12""#,
    ];
    check(json!({"type": "string"}), &right, &wrong);
    let limits = json!({"type": "string", "minLength": 2, "maxLength": 3});
    check(
        limits,
        &[r#""ab""#, r#""é\n北""#, r#""\ud83d\ude00a""#],
        &[r#""a""#, r#""abcd""#],
    );
    let both = json!({"type": "string", "pattern": "^a+$", "maxLength": 2});
    check(
        both,
        &[r#""a""#, r#""aa""#],
        &[r#""aaa""#, r#""""#, r#""b""#],
    );
    let format = json!({"type": "string", "format": "date"});
    check(
        format,
        &[r#""2025-01-31""#],
        &[r#""2025-02-31""#, r#""today""#],
    );
}

#[test]
fn checks_numbers() {
    let range = json!({"type": "integer", "minimum": -3, "exclusiveMaximum": 12});
    check(range, &["-3", "0", "11"], &["-4", "12", "1.0", "1e0"]);
    let steps = json!({"type": "integer", "minimum": 1, "maximum": 20, "multipleOf": 7});
    check(steps, &["7", "14"], &["0", "1", "21", "15"]);
    let cents = json!({"type": "number", "multipleOf": 0.25, "minimum": 0});
    check(
        cents,
        &["0", "1.5", "2.25", "3.0", "10"],
        &["0.1", "2.255", "-1"],
    );
    check(
        json!({"type": "integer", "format": "uint8"}),
        &["0", "255"],
        &["256", "-1"],
    );
    let first = json!({"allOf": [{"minimum": 1}, {"exclusiveMinimum": 1}], "type": "number"});
    check(first, &["1.1", "2"], &["1", "1.0"]);
}

#[test]
fn checks_objects() {
    let schema = json!({
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "string"}, "c": {}},
        "required": ["b"],
        "additionalProperties": false,
    });
    let right = [
        r#"{"b":"x"}"#,
        "{ \"a\": 1,\n  \"b\": \"x\", \"c\": [1, {}]\n}",
        r#"{"b":"","c":null}"#,
    ];
    let wrong = [
        "{}",
        r#"{"a":1}"#,
        r#"{"b":1}"#,
        r#"{"b":"x","d":1}"#,
        r#"{"b":"x",}"#,
        r#"{"b":"x" "c":1}"#,
    ];
    check(schema, &right, &wrong);

    let open = json!({"type": "object", "properties": {"a": {"type": "integer"}}});
    check(
        open,
        &[
            "{}",
            r#"{"a":1}"#,
            r#"{"b":"x"}"#,
            r#"{"a":1,"ab":[],"b":{}}"#,
        ],
        &[r#"{"a":"x"}"#, r#"{"b":1,"a":"x"}"#, r#"{"\u0061":"x"}"#],
    );
    let typed =
        json!({"type": "object", "additionalProperties": {"type": "integer"}, "required": ["x y"]});
    check(
        typed,
        &[r#"{"x y":1}"#, r#"{"x y":1,"z":2}"#],
        &["{}", r#"{"x y":"1"}"#, r#"{"z":1}"#],
    );
    let named = json!({
        "type": "object",
        "patternProperties": {"^n_": {"type": "integer"}, "s$": {"minimum": 5}},
        "additionalProperties": {"type": "string"},
    });
    check(
        named,
        &[
            r#"{"n_a":1,"b":"x"}"#,
            r#"{"n_s":5}"#,
            r#"{"s":7}"#,
            r#"{"s":"x"}"#,
        ],
        &[r#"{"n_a":"x"}"#, r#"{"b":1}"#, r#"{"n_s":4}"#, r#"{"s":4}"#],
    );
}

#[test]
fn checks_lists() {
    let schema =
        json!({"type": "array", "items": {"type": "integer"}, "minItems": 1, "maxItems": 3});
    check(
        schema,
        &["[1]", "[1, 2,3]", "[\n  1\n]"],
        &["[]", "[1,2,3,4]", "[1,]", "[\"a\"]"],
    );
    let pair = json!({"type": "array", "prefixItems": [{"type": "integer"}, {"type": "string"}], "items": false});
    check(
        pair,
        &["[]", "[1]", r#"[1,"a"]"#],
        &[r#"["a"]"#, r#"[1,"a",2]"#],
    );
    let more = json!({"type": "array", "prefixItems": [{"type": "integer"}], "items": {"type": "null"}, "minItems": 2, "maxItems": 3});
    check(
        more,
        &["[1,null]", "[1,null,null]"],
        &["[1]", "[1,1]", "[1,null,null,null]"],
    );
    check(json!({"type": "array", "maxItems": 0}), &["[]"], &["[1]"]);
}

#[test]
fn checks_several_schemas_at_once() {
    let fixed = json!({"enum": ["a", 1, null, [1, "x"]]});
    check(
        fixed,
        &[r#""a""#, "1", "null", r#"[1, "x"]"#],
        &[r#""b""#, "2", "[1]"],
    );
    let filtered = json!({"enum": ["a", "bcd", 5], "type": "string", "maxLength": 2});
    check(filtered, &[r#""a""#], &[r#""bcd""#, "5"]);
    // `anyOf` next to other rules
    let schema = json!({
        "type": "object",
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
        "additionalProperties": false,
    });
    check(
        schema,
        &[r#"{"a":1}"#, r#"{"b":1}"#, r#"{"a":1,"b":2}"#],
        &["{}", r#"{"c":1}"#],
    );
    let all = json!({
        "allOf": [
            {"$ref": "#/$defs/base"},
            {"properties": {"b": {"minimum": 3}}, "required": ["b"]},
        ],
        "$defs": {"base": {"type": "object", "properties": {"b": {"type": "integer"}}}},
    });
    check(all, &[r#"{"b":3}"#], &["{}", r#"{"b":2}"#, r#"{"b":"x"}"#]);
    let one = json!({"oneOf": [
        {"type": "object", "properties": {"t": {"const": "a"}, "x": {"type": "integer"}}, "required": ["t", "x"]},
        {"type": "object", "properties": {"t": {"const": "b"}}, "required": ["t"]},
        {"type": "null"},
    ]});
    check(
        one,
        &[r#"{"t":"a","x":1}"#, r#"{"t":"b"}"#, "null"],
        &[r#"{"t":"a"}"#, r#"{"t":"c"}"#],
    );
}

#[test]
fn schemas_can_contain_themselves() {
    let tree = json!({
        "$ref": "#/$defs/tree",
        "$defs": {"tree": {
            "type": "object",
            "properties": {"v": {"type": "integer"}, "next": {"type": "array", "items": {"$ref": "#/$defs/tree"}}},
            "required": ["v"],
            "additionalProperties": false,
        }},
    });
    let deep = (0..200).fold(r#"{"v":1}"#.to_owned(), |text, _| {
        format!(r#"{{"v":1,"next":[{text}]}}"#)
    });
    let right = [r#"{"v":1,"next":[{"v":2},{"v":3,"next":[]}]}"#, &deep];
    check(
        tree,
        &right,
        &[r#"{"v":1,"next":[{}]}"#, &deep[..deep.len() - 1]],
    );
    // Without an end, nothing fits to a schema that needs itself.
    let endless = json!({"type": "object", "properties": {"a": {"$ref": "#"}}, "required": ["a"]});
    let endless = machine(&endless, &Style::Json, None);
    assert_eq!(endless.start(), DEAD);
    let itself = machine(&json!({"$ref": "#"}), &Style::Json, None);
    assert_ne!(itself.start(), DEAD);
}

#[test]
fn says_what_it_does_not_support() {
    for (schema, error) in [
        (
            json!({"properties": {"a": {"not": {}}}}),
            "`/properties/a/not` is not supported",
        ),
        (
            json!({"type": "array", "uniqueItems": true}),
            "`/uniqueItems` is not supported",
        ),
        (
            json!({"type": "string", "pattern": "(?=a)"}),
            "`/pattern` is not supported",
        ),
        (
            json!({"type": "string", "format": "color"}),
            "`/format` is not supported",
        ),
        (json!({"type": "text"}), "`/type` has an unknown name"),
        (json!({"$ref": "#/a"}), "`/$ref` leads nowhere"),
        (json!({"$ref": "http://a"}), "`/$ref` has to begin with `#`"),
        (
            json!({"oneOf": [{"type": "integer"}, {"type": "number"}]}),
            "`/oneOf` has two schemas",
        ),
        (json!({"items": {"if": {}}}), "`/items/if` is not supported"),
        (
            json!({"type": "integer", "multipleOf": 0}),
            "`/multipleOf` is not supported",
        ),
        (
            json!({"type": "string", "minLength": -1}),
            "`/minLength` has to be a whole number",
        ),
    ] {
        let found = compile(&mut Nodes::default(), &schema, &Style::Json, None).unwrap_err();
        assert!(found.contains(error), "{schema}: {found}");
    }
}

#[test]
fn values_can_be_written_in_other_ways() {
    let schema = json!({
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "days": {"type": "integer"},
            "unit": {"enum": ["c", "f"]},
            "more": {"type": "object", "properties": {"k": {"type": ["string", "null"]}}, "additionalProperties": false},
        },
        "required": ["city"],
    });
    let python = Values {
        middle: b"=".into(),
        between: b", ".into(),
        ..Values::default()
    };
    let mut found = machine(&schema, &Style::Python, Some(&python));
    for text in [
        "city='It\\'s'",
        r#"city="a", days=2, unit='c'"#,
        "city='', more={'k': None}",
    ] {
        assert!(fits(&mut found, text), "{text}");
    }
    for text in [
        "",
        "days=2",
        "city='a',days='b'",
        "city=a",
        "city='a', unit='x'",
    ] {
        assert!(!fits(&mut found, text), "{text}");
    }

    let tags = Values {
        start: b"<p=".into(),
        middle: b">\n".into(),
        other_middle: Vec::new(),
        end: b"\n</p>\n".into(),
        between: Vec::new(),
        is_raw: true,
    };
    let mut found = machine(&schema, &Style::Json, Some(&tags));
    for text in [
        "<p=city>\n\"a\"\n<b>\n</p>\n",
        "<p=city>\nx\n</p>\n<p=days>\n3\n</p>\n<p=unit>\nf\n</p>\n<p=more>\n{\"k\": \"x\"}\n</p>\n",
    ] {
        assert!(fits(&mut found, text), "{text}");
    }
    for text in [
        "<p=city>\nx",
        "<p=city>\nx\n</p>\n<p=days>\nx\n</p>\n",
        "<p=city>\nx\n</p>\n<p=unit>\nx\n</p>\n",
    ] {
        assert!(!fits(&mut found, text), "{text}");
    }

    let marks = Style::Marks(b"<q>".into());
    let gemma = Values {
        middle: b":".into(),
        between: b",".into(),
        ..Values::default()
    };
    let mut found = machine(&schema, &marks, Some(&gemma));
    for text in [
        "city:<q>It's {1}<q>",
        "city:<q><q>,days:1,more:{k:<q>a<q>},unit:<q>c<q>",
    ] {
        assert!(fits(&mut found, text), "{text}");
    }
    for text in ["city:a", "city:<q>a<q>,unit:<q>x<q>", "city:<q>a"] {
        assert!(!fits(&mut found, text), "{text}");
    }
}

/// Bytes, and some longer pieces of text
fn vocabulary() -> Vocabulary {
    let bytes = (0..=255u8).map(|byte| vec![byte]);
    let words = [
        "{\"", "\":", "\": ", ", \"", "\"}", "},", " \"", "true", "é", "12", "00", "  ", "\n ",
        "ab", "name",
    ];
    let words = words.iter().map(|word| word.as_bytes().to_vec());
    let end = [(b"<end>".to_vec(), true)];
    Vocabulary::new(bytes.chain(words).map(|bytes| (bytes, false)).chain(end))
}

#[test]
fn random_tokens_always_fit() {
    let schemas = [
        json!({"type": "object", "properties": {
            "name": {"type": "string", "minLength": 1, "maxLength": 9},
            "age": {"type": "integer", "minimum": 0, "maximum": 130},
            "tags": {"type": "array", "items": {"enum": ["a", "ab", "c"]}, "maxItems": 4},
            "at": {"type": "string", "format": "date-time"},
            "size": {"type": "number", "multipleOf": 0.5, "minimum": -3, "maximum": 1000},
        }, "required": ["name", "age", "at"], "additionalProperties": false}),
        json!({"type": "array", "minItems": 2, "items": {"anyOf": [
            {"type": "string", "pattern": "^[a-c]+é?$", "maxLength": 5}, {"type": "boolean"}, {"type": "null"},
        ]}}),
        json!({"type": "object", "patternProperties": {"^a": {"type": "integer"}}, "additionalProperties": {"type": "string"}}),
        json!({}),
    ];
    let vocabulary = Arc::new(vocabulary());
    let mut seed = 1u64;
    let mut random = |limit: usize| {
        seed = seed
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as usize % limit
    };
    for schema in schemas {
        let mut nodes = Nodes::default();
        let root = compile(&mut nodes, &schema, &Style::Json, None).unwrap();
        let grammar = Grammar::new(nodes, root, vocabulary.clone()).unwrap();
        for _ in 0..150 {
            let mut matcher = grammar.matcher();
            let mut text = Vec::new();
            for count in 0.. {
                // After a while, it should come to an end.
                if matcher.can_end() && (count > 60 || random(8) == 0) || matcher.is_done() {
                    break;
                }
                let mask = matcher.allowed();
                let is_allowed = |token: &usize| mask[token / 64] >> (token % 64) & 1 == 1;
                let allowed: Vec<_> = (0..272).filter(is_allowed).collect();
                assert!(
                    !allowed.is_empty(),
                    "{} leads nowhere",
                    String::from_utf8_lossy(&text)
                );
                let ends: Vec<_> = allowed
                    .iter()
                    .copied()
                    .filter(|token| {
                        b"\"]},:0123456789-TZ.".contains(&(*token as u8)) && *token < 256
                    })
                    .collect();
                let from = if count > 60 && !ends.is_empty() && random(4) > 0 {
                    &ends
                } else {
                    &allowed
                };
                let token = from[random(from.len())] as u32;
                assert!(matcher.push(token));
                text.extend(vocabulary.bytes(token));
                if count > 3000 {
                    text.clear();
                    break;
                }
            }
            if text.is_empty() {
                continue;
            }
            let text = String::from_utf8(text).expect("not a text");
            let value: Value =
                serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"));
            // What is valid in the usual form fits, too.
            let mut machine = machine(&schema, &Style::Json, None);
            assert!(fits(&mut machine, &value.to_string()), "{text}");
        }
    }
}

#[test]
fn does_not_get_lost_when_it_forgets() {
    let vocabulary = Arc::new(vocabulary());
    let mut nodes = Nodes::default();
    let schema = json!({"type": "string", "maxLength": 40_000});
    let root = compile(&mut nodes, &schema, &Style::Json, None).unwrap();
    let grammar = Grammar::new(nodes, root, vocabulary).unwrap();
    let (mut first, mut second) = (grammar.matcher(), grammar.matcher());
    assert!(first.push(u32::from(b'"')) && second.push(u32::from(b'"')));
    for _ in 0..31_000 {
        assert!(first.push(u32::from(b'a')));
    }
    first.allowed();
    assert_ne!(first.round, second.round);
    assert!(second.push(u32::from(b'"')) && second.is_done());
    assert!(!first.can_end() && first.push(u32::from(b'"')) && first.is_done());
}

#[test]
fn no_schema_is_too_deep() {
    // Each of these could be a problem for a server.
    let same = json!({"type": "object", "minProperties": 0, "enum": [1, 2], "$ref": "#"});
    assert!(compile(&mut Nodes::default(), &same, &Style::Json, None).is_ok());
    let again = json!({"oneOf": [
        {"type": "null"},
        {"type": "object", "properties": {"a": {"$ref": "#"}}, "required": ["a"]},
    ]});
    check(
        again,
        &["null", r#"{"a":{"a":null}}"#],
        &["1", r#"{"a":1}"#],
    );
    let mut chain = serde_json::Map::new();
    for at in 0..5_000 {
        let next = json!({"anyOf": [{"$ref": format!("#/$defs/{}", at + 1)}, {"const": at}]});
        chain.insert(at.to_string(), next);
    }
    chain.insert("5000".into(), json!({"const": "end"}));
    let chain = json!({"$defs": chain, "$ref": "#/$defs/0"});
    check(chain, &["0", "4999", "\"end\""], &["5000"]);
    let names = (0..3_000).map(|at| (format!("a{at}"), json!({"type": "null"})));
    let names: serde_json::Map<_, _> = names.collect();
    let many = json!({"type": "object", "properties": names, "additionalProperties": false});
    check(
        many,
        &["{}", r#"{"a0":null,"a2999":null}"#],
        &[r#"{"b":null}"#],
    );
    let names = json!({"type": "object", "patternProperties": {"[a-z0-9]{1,255}": {"const": 1}}});
    check(names, &[r#"{"a":1,"-":2}"#], &[r#"{"-a-":2}"#]);
    let long = json!({"type": "string", "pattern": "^([a-z][0-9])+$", "minLength": 10000});
    check(long, &[], &[r#""a1a1""#, r#""a1b"#]);
}

/// Goes through a folder with files like in JSONSchemaBench's `maskbench/data`: a schema, and
/// examples that are right or wrong. Set `SCHEMAS` to it.
#[test]
#[ignore = "needs JSONSchemaBench"]
fn examples_are_right_or_wrong() {
    #[derive(Default)]
    struct Found {
        good: usize,
        schemas: usize,
        slow: Vec<(std::time::Duration, String)>,
        refused: std::collections::HashMap<String, usize>,
        problems: Vec<String>,
    }
    let files = std::fs::read_dir(std::env::var("SCHEMAS").unwrap()).unwrap();
    let mut files: Vec<_> = files.map(|file| file.unwrap().path()).collect();
    files.sort();
    let check = |files: &[std::path::PathBuf]| {
        let mut found = Found::default();
        for file in files {
            let name = file.file_name().unwrap().to_string_lossy();
            let text = std::fs::read(file).unwrap();
            let Ok(text) = serde_json::from_slice::<Value>(&text) else {
                continue;
            };
            let begin = std::time::Instant::now();
            let mut nodes = Nodes::default();
            let root = match compile(&mut nodes, &text["schema"], &Style::Json, None) {
                Ok(root) => root,
                Err(error) => {
                    let rule = error.split('`').nth(1).unwrap_or_default();
                    let rule = rule.rsplit('/').next().unwrap_or_default();
                    let why = error.rsplit('`').next().unwrap_or_default();
                    *found.refused.entry(format!("{rule}{why}")).or_default() += 1;
                    continue;
                }
            };
            found.schemas += 1;
            let mut machine = Machine::new(nodes, root);
            for test in text["tests"].as_array().unwrap() {
                let written = test["data"].to_string();
                machine.clean();
                let fits = fits(&mut machine, &written);
                if fits == test["valid"].as_bool().unwrap() {
                    found.good += 1;
                } else {
                    // Where it goes wrong
                    let mut state = machine.start();
                    let mut bytes = written.bytes();
                    let is_dead = |byte| {
                        state = machine.step(state, byte);
                        state == DEAD
                    };
                    let at = bytes.position(is_dead).unwrap_or(written.len() - 1);
                    let around = &written.as_bytes()[at.saturating_sub(120)..=at];
                    let around = String::from_utf8_lossy(around);
                    found
                        .problems
                        .push(format!("{name}: fits {fits}: {around}"));
                }
            }
            found.slow.push((begin.elapsed(), name.into_owned()));
        }
        found
    };
    let threads = std::thread::available_parallelism().map_or(4, |count| count.get().min(48));
    let size = 4;
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut all = Found::default();
    std::thread::scope(|scope| {
        let work = || {
            let mut found = Vec::new();
            loop {
                let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                match files.chunks(size).nth(at) {
                    Some(files) => found.push(check(files)),
                    None => return found,
                }
            }
        };
        let threads: Vec<_> = (0..threads).map(|_| scope.spawn(work)).collect();
        for found in threads.into_iter().flat_map(|it| it.join().unwrap()) {
            all.good += found.good;
            all.schemas += found.schemas;
            all.slow.extend(found.slow);
            all.problems.extend(found.problems);
            for (why, count) in found.refused {
                *all.refused.entry(why).or_default() += count;
            }
        }
    });
    let mut refused: Vec<_> = all.refused.into_iter().collect();
    refused.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
    all.slow.sort();
    println!("{} schemas of {}", all.schemas, files.len());
    println!("{} right, {} not", all.good, all.problems.len());
    println!("not supported: {refused:#?}");
    println!(
        "slowest: {:#?}",
        all.slow.iter().rev().take(5).collect::<Vec<_>>()
    );
    println!("{:#?}", all.problems.iter().take(400).collect::<Vec<_>>());
    // Only the order of properties can be a reason to refuse something right.
    let is_wrong = |problem: &String| problem.contains(": fits true:");
    assert!(!all.problems.iter().any(is_wrong));
}
