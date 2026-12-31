use std::{
    hash::{BuildHasher, RandomState},
    sync::atomic::{AtomicU64, Ordering},
};

use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::{Error, Result};

/// A function that a model can ask for.
///
/// The model only sees this description. The app runs the function itself, see
/// [`TextRequest::tools`](crate::TextRequest::tools).
///
/// ```
/// use llm::Tool;
/// use serde_json::json;
///
/// let weather = Tool::new("get_weather")
///     .description("The weather in a city")
///     .parameters(json!({
///         "type": "object",
///         "properties": { "city": { "type": "string" } },
///         "required": ["city"],
///     }));
/// ```
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Tool {
    /// Its name, without spaces
    pub name: String,
    /// What it does and when to use it
    pub description: Option<String>,
    /// A JSON schema for the arguments, which are always an object
    pub parameters: Value,
    /// Whether the arguments always follow the schema
    pub is_strict: bool,
}

impl Tool {
    /// A function without arguments, until [`parameters`](Self::parameters) says more.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            description: None,
            parameters: json!({"type": "object", "properties": {}}),
            is_strict: false,
        }
    }

    /// A function whose arguments are the fields of a type. The model can only write arguments
    /// that [`ToolCall::parse`] can read.
    ///
    /// ```
    /// #[derive(serde::Deserialize, schemars::JsonSchema)]
    /// struct Place {
    ///     /// The name of the city
    ///     city: String,
    /// }
    ///
    /// let weather = llm::Tool::of::<Place>("get_weather").description("The weather in a city");
    /// ```
    #[cfg(feature = "schemars")]
    pub fn of<T: schemars::JsonSchema>(name: impl Into<String>) -> Self {
        let mut schema = schema_of::<T>();
        // These are not for the model.
        if let Some(schema) = schema.as_object_mut() {
            schema.retain(|name, _| name != "$schema" && name != "title");
        }
        Self::new(name).parameters(schema).strict(true)
    }

    /// What it does and when to use it. The model decides by this text.
    #[must_use]
    pub fn description(mut self, text: impl Into<String>) -> Self {
        self.description = Some(text.into());
        self
    }

    /// The arguments, as a JSON schema.
    #[must_use]
    pub fn parameters(mut self, schema: impl Into<Value>) -> Self {
        self.parameters = schema.into();
        self
    }

    /// With `true`, the model can only write arguments that follow the schema.
    #[must_use]
    pub fn strict(mut self, is_strict: bool) -> Self {
        self.is_strict = is_strict;
        self
    }

    /// As in OpenAI's API, which most chat templates expect
    pub(crate) fn to_json(&self) -> Value {
        let mut function = json!({"name": self.name});
        if let Some(text) = &self.description {
            function["description"] = text.as_str().into();
        }
        function["parameters"] = self.parameters.clone();
        json!({"type": "function", "function": function})
    }

    /// The schema of an argument, if it says anything about it
    pub(crate) fn argument(&self, name: &str) -> Option<&Value> {
        self.parameters.get("properties")?.get(name)
    }
}

/// The JSON schema of a type
#[cfg(feature = "schemars")]
pub(crate) fn schema_of<T: schemars::JsonSchema>() -> Value {
    schemars::SchemaGenerator::default()
        .into_root_schema_for::<T>()
        .into()
}

/// A model asks for a function.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ToolCall {
    /// Connects the call with its result, see [`Message::tool`](crate::Message::tool)
    pub id: String,
    /// The name of the tool
    pub name: String,
    /// The arguments as JSON, as the model wrote them. They can be wrong: check them, or use
    /// [`parse`](Self::parse).
    pub arguments: String,
}

impl ToolCall {
    /// A call from an earlier part of a chat.
    pub fn new(
        id: impl Into<String>,
        name: impl Into<String>,
        arguments: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            name: name.into(),
            arguments: arguments.into(),
        }
    }

    /// A call that the model just wrote
    pub(crate) fn written(name: String, arguments: String) -> Self {
        Self {
            id: new_id(),
            name,
            arguments,
        }
    }

    /// The arguments as a type of your own.
    ///
    /// ```
    /// # let call = llm::ToolCall::new("1", "get_weather", r#"{"city": "Paris"}"#);
    /// #[derive(serde::Deserialize)]
    /// struct Place {
    ///     city: String,
    /// }
    ///
    /// let place: Place = call.parse()?;
    /// assert_eq!(place.city, "Paris");
    /// # Ok::<(), llm::Error>(())
    /// ```
    pub fn parse<T: DeserializeOwned>(&self) -> Result<T> {
        serde_json::from_str(&self.arguments).map_err(Error::Parse)
    }
}

/// A name that no other call has, also after a restart
fn new_id() -> String {
    static COUNT: AtomicU64 = AtomicU64::new(0);
    // The standard library has random numbers only for its own hash maps.
    let count = COUNT.fetch_add(1, Ordering::Relaxed);
    let random = [0, 1].map(|part| RandomState::new().hash_one((count, part)));
    format!("call_{:016x}{:08x}", random[0], random[1] as u32)
}

/// Whether a model has to use tools.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolChoice {
    /// The model decides.
    #[default]
    Auto,
    /// It cannot use them, and does not see them.
    None,
    /// It has to call at least one.
    Required,
    /// It has to call the one with this name.
    Tool(String),
}
