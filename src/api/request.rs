use std::{
    fmt,
    future::{Future, IntoFuture},
    pin::Pin,
    sync::{Arc, PoisonError},
};

use serde_json::Value;

use super::{Model, Reply, ReplyStream};
use crate::{
    Capability, Error, Feature, Modality, ReasoningEffort, Request, Result, Role, Tool, ToolChoice,
    chat::{
        Answer, Answers, Arguments, Calls, Message, Messages, Prompt, StopWords, Text, Writing,
    },
    grammar::{Grammar, Nodes, Style, Vocabulary, compile},
    image::Placed,
};

/// Grammars that are kept for the next request
const MOST_GRAMMARS: usize = 8;

/// Something to write, from [`Model::chat`] or [`Model::complete`].
///
/// ```no_run
/// # fn main() -> llm::Result<()> {
/// # let model = llm::Model::open("qwen3.5:4b")?;
/// let reply = model.chat("Why is the sky blue?").max_tokens(500).wait()?;
/// # Ok(())
/// # }
/// ```
///
/// [`wait`](Self::wait) returns the whole reply, and [`stream`](Self::stream) each
/// piece as it is written. In async code, use `.await`.
///
/// How it chooses tokens comes from the model's `generation_config.json`, unless you
/// set it here.
#[derive(Clone)]
#[must_use = "nothing happens before `wait`, `stream` or `.await`"]
pub struct TextRequest {
    model: Model,
    input: Input,
    arguments: Arguments,
    effort: Option<ReasoningEffort>,
    tools: Vec<Tool>,
    tool_choice: ToolChoice,
    parallel_tool_calls: bool,
    schema: Option<Value>,
    stop: Vec<String>,
    /// Without its tokens
    request: Request,
}

#[derive(Debug, Clone)]
enum Input {
    Chat(Vec<Message>),
    Text(String),
}

impl TextRequest {
    pub(super) fn chat(model: Model, messages: Messages) -> Self {
        Self::new(model, Input::Chat(messages.0))
    }

    pub(super) fn complete(model: Model, text: String) -> Self {
        Self::new(model, Input::Text(text))
    }

    fn new(model: Model, input: Input) -> Self {
        let settings = &model.0.settings;
        let request = Request::new([])
            .temperature(settings.temperature)
            .top_k(settings.top_k)
            .top_p(settings.top_p)
            .min_p(settings.min_p)
            .repetition_penalty(settings.repetition_penalty)
            .stop(model.0.tokenizer.special_tokens().eos.clone());
        Self {
            model,
            input,
            arguments: Arguments::new(),
            effort: None,
            tools: Vec::new(),
            tool_choice: ToolChoice::Auto,
            parallel_tool_calls: true,
            schema: None,
            stop: Vec::new(),
            request,
        }
    }

    /// The most new tokens, with reasoning. Without it, only the model and the cache
    /// are the limit.
    pub fn max_tokens(mut self, count: usize) -> Self {
        self.request = self.request.max_tokens(count);
        self
    }

    /// How much is left to chance. 0 always takes the most likely token.
    /// See [`Request::temperature`].
    pub fn temperature(mut self, temperature: f32) -> Self {
        self.request = self.request.temperature(temperature);
        self
    }

    /// Chooses only from this many of the most likely tokens. 0 means all.
    pub fn top_k(mut self, count: usize) -> Self {
        self.request = self.request.top_k(count);
        self
    }

    /// Chooses only from the most likely tokens that have this probability
    /// together. 1 means all.
    pub fn top_p(mut self, probability: f32) -> Self {
        self.request = self.request.top_p(probability);
        self
    }

    /// Leaves out tokens with less than this share of the probability that the most likely
    /// one has. 0 means all.
    pub fn min_p(mut self, share: f32) -> Self {
        self.request = self.request.min_p(share);
        self
    }

    /// Above 1, tokens that are already there become less likely.
    /// See [`Request::repetition_penalty`].
    pub fn repetition_penalty(mut self, penalty: f32) -> Self {
        self.request = self.request.repetition_penalty(penalty);
        self
    }

    /// Makes the choices repeatable. See [`Request::seed`].
    pub fn seed(mut self, seed: u64) -> Self {
        self.request = self.request.seed(seed);
        self
    }

    /// Ends the text before any of these words. They do not count in reasoning.
    pub fn stop<W: Into<String>>(mut self, words: impl IntoIterator<Item = W>) -> Self {
        self.stop = words.into_iter().map(Into::into).collect();
        self
    }

    /// How much to think before the answer. Without it, the model does what its publisher
    /// chose. It is an [error](Error::Unsupported) if the model cannot reason, or if it always
    /// does and should not.
    ///
    /// ```no_run
    /// # fn main() -> llm::Result<()> {
    /// # let model = llm::Model::open("qwen3.5:4b")?;
    /// use llm::ReasoningEffort;
    ///
    /// let request = model.chat("Hello!").reasoning_effort(ReasoningEffort::None);
    /// # Ok(())
    /// # }
    /// ```
    pub fn reasoning_effort(mut self, effort: ReasoningEffort) -> Self {
        self.effort = Some(effort);
        self
    }

    /// Functions that the model can ask for. It is an [error](Error::Unsupported) if the model
    /// cannot use tools.
    ///
    /// The app runs them, and goes on with the chat:
    ///
    /// ```no_run
    /// # fn main() -> llm::Result<()> {
    /// # let model = llm::Model::open("qwen3.5:4b")?;
    /// use llm::{Message, Tool};
    /// use serde_json::json;
    ///
    /// let weather = Tool::new("get_weather")
    ///     .description("The weather in a city")
    ///     .parameters(json!({
    ///         "type": "object",
    ///         "properties": { "city": { "type": "string" } },
    ///         "required": ["city"],
    ///     }));
    /// let mut chat = vec![Message::user("Is it warm in Paris?")];
    /// let reply = model.chat(&chat).tools([weather.clone()]).wait()?;
    ///
    /// chat.push(reply.message());
    /// for call in reply.tool_calls() {
    ///     println!("{} with {}", call.name, call.arguments);
    ///     chat.push(Message::tool(&call.id, "24 °C"));
    /// }
    /// let answer = model.chat(&chat).tools([weather]).wait()?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn tools(mut self, tools: impl IntoIterator<Item = Tool>) -> Self {
        self.tools = tools.into_iter().collect();
        self
    }

    /// Whether the model has to use a tool. By default, it decides that itself.
    pub fn tool_choice(mut self, choice: ToolChoice) -> Self {
        self.tool_choice = choice;
        self
    }

    /// With `false`, the answer ends after the first call.
    pub fn parallel_tool_calls(mut self, is_allowed: bool) -> Self {
        self.parallel_tool_calls = is_allowed;
        self
    }

    /// The answer will be JSON that fits to this [schema](https://json-schema.org). Only
    /// reasoning is free, and calls of tools.
    ///
    /// The model does not see the schema, so also say in the prompt what you want.
    ///
    /// ```no_run
    /// # fn main() -> llm::Result<()> {
    /// # let model = llm::Model::open("qwen3.5:4b")?;
    /// use serde_json::json;
    ///
    /// #[derive(serde::Deserialize)]
    /// struct City {
    ///     name: String,
    ///     people: u64,
    /// }
    ///
    /// let schema = json!({
    ///     "type": "object",
    ///     "properties": {
    ///         "name": { "type": "string" },
    ///         "people": { "type": "integer", "minimum": 0 },
    ///     },
    ///     "required": ["name", "people"],
    ///     "additionalProperties": false,
    /// });
    /// let question = "What is the capital of Japan, and how many people live there?";
    /// let reply = model.chat(question).json_schema(schema).wait()?;
    /// let city: City = reply.parse()?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// A rule that `llm` cannot check is an [error](Error::Input), and never ignored. If
    /// [`max_tokens`](Self::max_tokens) ends the answer early, the JSON is not complete, and
    /// [`finish`](crate::Summary::finish) says so.
    pub fn json_schema(mut self, schema: impl Into<Value>) -> Self {
        self.schema = Some(schema.into());
        self
    }

    /// The answer will be JSON for this type. The same as [`json_schema`](Self::json_schema)
    /// with the schema of the type.
    ///
    /// ```no_run
    /// # fn main() -> llm::Result<()> {
    /// # let model = llm::Model::open("qwen3.5:4b")?;
    /// #[derive(serde::Deserialize, schemars::JsonSchema)]
    /// struct City {
    ///     name: String,
    ///     people: u64,
    /// }
    ///
    /// let request = model.chat("The capital of Japan, and how many people live there?");
    /// let city: City = request.output::<City>().wait()?.parse()?;
    /// # Ok(())
    /// # }
    /// ```
    #[cfg(feature = "schemars")]
    pub fn output<T: schemars::JsonSchema>(self) -> Self {
        self.json_schema(crate::chat::schema_of::<T>())
    }

    /// Sets a value for the model's chat template. Which ones there are depends on the
    /// model. For reasoning, [`reasoning_effort`](Self::reasoning_effort) works with all of
    /// them.
    ///
    /// ```no_run
    /// # fn main() -> llm::Result<()> {
    /// # let model = llm::Model::open("qwen3.5:4b")?;
    /// let request = model.chat("Hello!").template_value("enable_thinking", false);
    /// # Ok(())
    /// # }
    /// ```
    pub fn template_value(mut self, name: impl Into<String>, value: impl Into<Value>) -> Self {
        self.arguments.insert(name.into(), value.into());
        self
    }

    /// The tools that the model gets to see
    fn shown_tools(&self) -> &[Tool] {
        match self.tool_choice {
            ToolChoice::None => &[],
            _ => &self.tools,
        }
    }

    /// Whether the model can do what this asks for.
    fn check(&self) -> Result<()> {
        let error = |message: String| Err(Error::Input(message));
        if self.stop.iter().any(String::is_empty) {
            return error("a stop word cannot be empty".into());
        }
        if self.schema.is_some() {
            self.model.needs(Capability::StructuredOutputs)?;
        }
        let Input::Chat(messages) = &self.input else {
            if !self.shown_tools().is_empty() {
                return error("tools only work in a chat".into());
            }
            return Ok(());
        };
        if messages
            .iter()
            .any(|message| message.images().next().is_some())
            && self.model.0.pictures.is_none()
        {
            return Err(self.model.unsupported(Feature::Input(Modality::Image)));
        }
        let is_about_tools =
            |message: &Message| message.role == Role::Tool || !message.tool_calls.is_empty();
        if !self.shown_tools().is_empty() || messages.iter().any(is_about_tools) {
            self.model.needs(Capability::Tools)?;
        }
        for (index, tool) in self.tools.iter().enumerate() {
            let name = &tool.name;
            let is_plain = |char: char| char.is_ascii_alphanumeric() || "_-.".contains(char);
            if name.is_empty() || !name.chars().all(is_plain) {
                return error(format!(
                    "the tool name `{name}` can only have letters, digits, `_`, `-` and `.`"
                ));
            }
            if self.tools[..index].iter().any(|other| other.name == *name) {
                return error(format!("there are two tools with the name `{name}`"));
            }
            if !tool.parameters.is_object() {
                return error(format!(
                    "the parameters of the tool `{name}` are not a schema"
                ));
            }
        }
        match &self.tool_choice {
            ToolChoice::Required if self.tools.is_empty() => {
                error("a tool is required, but there is none".into())
            }
            ToolChoice::Tool(name) if self.tools.iter().all(|tool| tool.name != *name) => {
                error(format!("there is no tool with the name `{name}`"))
            }
            _ => Ok(()),
        }
    }

    /// The rules for the answer, if it is not free
    fn grammar(&self, prompt: &[u32]) -> Result<Option<Grammar>> {
        let tools = self.shown_tools();
        let must_call = match &self.tool_choice {
            ToolChoice::Auto | ToolChoice::None => false,
            ToolChoice::Required | ToolChoice::Tool(_) => true,
        };
        let is_strict = tools.iter().any(|tool| tool.is_strict);
        if self.schema.is_none() && !must_call && !is_strict {
            return Ok(None);
        }
        let parts = &*self.model.0;
        // The prompt only matters for whether it begins or ends the reasoning.
        let last = &prompt[prompt.len().saturating_sub(16)..];
        let key = format!(
            "{last:?} {:?} {:?} {} {:?}",
            self.schema, self.tool_choice, self.parallel_tool_calls, tools
        );
        let known = |grammars: &mut Vec<(String, Grammar)>| {
            let at = grammars.iter().position(|(other, _)| *other == key)?;
            // The last one was used last.
            let found = grammars.remove(at);
            grammars.push(found.clone());
            Some(found.1)
        };
        let lock = || {
            parts
                .rules
                .grammars
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
        };
        if let Some(grammar) = known(&mut lock()) {
            return Ok(Some(grammar));
        }

        let mut nodes = Nodes::default();
        let text = match &self.schema {
            _ if must_call => None,
            Some(schema) => {
                let schema = compile(&mut nodes, schema, &Style::Json, None);
                Some(Text::Rule(schema.map_err(Error::Input)?))
            }
            None => Some(Text::Any),
        };
        let mut answers = Answers {
            text,
            calls: None,
            tools: Vec::new(),
            is_parallel: self.parallel_tool_calls,
        };
        if let (false, Some(tool_use)) = (tools.is_empty(), &parts.tool_use) {
            let writing = match parts.rules.writing.get() {
                Some(writing) => writing,
                None => {
                    let found = Writing::find(self.model.template()?, &parts.tokenizer, tool_use)?;
                    parts.rules.writing.get_or_init(|| found)
                }
            };
            let is_chosen = |tool: &&Tool| match &self.tool_choice {
                ToolChoice::Tool(name) => tool.name == *name,
                _ => true,
            };
            let tools: Vec<_> = tools.iter().filter(is_chosen).collect();
            let calls = writing.calls(&mut nodes, &tools, self.parallel_tool_calls)?;
            answers.calls = Some((writing.start.clone(), calls));
            for tool in tools {
                let arguments = writing.arguments(&mut nodes, tool)?;
                answers.tools.push((tool.name.clone(), arguments));
            }
        }
        let root = match &self.input {
            Input::Chat(_) => parts.format.rules(prompt, &mut nodes, &answers)?,
            Input::Text(_) => answers.whole(&mut nodes),
        };
        let vocabulary = parts.rules.vocabulary.get_or_init(|| {
            let tokenizer = &parts.tokenizer;
            let tokens = (0..tokenizer.vocab_size() as u32).map(|id| {
                let bytes = tokenizer.token_bytes(id).unwrap_or_default().to_vec();
                (bytes, tokenizer.is_control(id))
            });
            Arc::new(Vocabulary::new(tokens))
        });
        let grammar = Grammar::new(nodes, root, vocabulary.clone());
        let nothing = || Error::Input("no value fits to the schema".into());
        let grammar = grammar.ok_or_else(nothing)?;
        let mut grammars = lock();
        if grammars.len() >= MOST_GRAMMARS {
            grammars.remove(0);
        }
        grammars.push((key, grammar.clone()));
        Ok(Some(grammar))
    }

    /// The values for the template
    fn all_arguments(&self) -> Result<Arguments> {
        let mut arguments = Arguments::new();
        if let Some(effort) = self.effort {
            let can_reason = self.model.supports(Capability::Reasoning);
            if can_reason {
                let found = self.model.0.thinking.arguments(effort);
                arguments = found.ok_or_else(|| self.model.unsupported(Feature::NoReasoning))?;
            } else if effort != ReasoningEffort::None {
                self.model.needs(Capability::Reasoning)?;
            }
        }
        arguments.extend(self.arguments.clone());
        Ok(arguments)
    }

    /// The tokens that the model will read. Pictures have many of them.
    pub fn tokens(&self) -> Result<Vec<u32>> {
        Ok(self.prompt()?.0)
    }

    /// The tokens, and which of them stand for pictures
    pub(crate) fn prompt(&self) -> Result<(Vec<u32>, Vec<Placed>)> {
        self.check()?;
        let tokenizer = self.model.tokenizer();
        match &self.input {
            Input::Chat(messages) => {
                let tool_use = self.model.0.tool_use;
                let prompt = Prompt {
                    messages,
                    tools: self.shown_tools(),
                    arguments: &self.all_arguments()?,
                    style: tool_use.map(|tools| tools.style).unwrap_or_default(),
                };
                let mut prompt = self.model.template()?.render(&prompt, tokenizer)?;
                if let Some((_, marks)) = &self.model.0.pictures {
                    prompt = marks.in_text(prompt);
                }
                let tokens = tokenizer.encode_prompt(&prompt)?;
                self.place(messages, tokens)
            }
            Input::Text(text) => {
                let mut tokens = tokenizer.special_tokens().prefix.clone();
                tokens.extend(tokenizer.encode(text)?);
                Ok((tokens, Vec::new()))
            }
        }
    }

    /// Gets all pictures ready, and makes room for them in the prompt.
    fn place(&self, messages: &[Message], tokens: Vec<u32>) -> Result<(Vec<u32>, Vec<Placed>)> {
        let mut images = messages.iter().flat_map(Message::images).peekable();
        if images.peek().is_none() {
            return Ok((tokens, Vec::new()));
        }
        let Some((cut, marks)) = &self.model.0.pictures else {
            return Err(self.model.unsupported(Feature::Input(Modality::Image)));
        };
        let patches = images.map(|image| cut.cut(image)).collect::<Result<_>>()?;
        marks.place(&tokens, cut, patches)
    }

    /// Starts to write. Returns the pieces as soon as they are there.
    pub fn stream(mut self) -> Result<ReplyStream> {
        let (tokens, pictures) = self.prompt()?;
        let grammar = self.grammar(&tokens)?;
        let has_tools = !self.shown_tools().is_empty();
        let parts = &*self.model.0;
        let stop = StopWords::new(self.stop);
        let mut answer = match self.input {
            Input::Chat(_) => Answer::new(&parts.tokenizer, parts.format.reader(&tokens), stop),
            Input::Text(_) => Answer::continued(&parts.tokenizer, &tokens, stop)?,
        };
        if let (true, Some(tool_use)) = (has_tools, parts.tool_use) {
            answer = answer.with_calls(Calls::new(tool_use.form, self.tools, &parts.tokenizer));
            let ends = &mut self.request.stop;
            ends.extend(tool_use.end.filter(|end| !ends.contains(end)));
        }
        let ends = self.request.stop.clone();
        let count = tokens.len();
        let generation = parts.engine.generate(
            self.request
                .tokens(tokens)
                .pictures(pictures)
                .grammar(grammar),
        )?;
        let calls = if self.parallel_tool_calls {
            usize::MAX
        } else {
            1
        };
        Ok(ReplyStream::new(generation, answer, ends, count, calls))
    }

    /// Waits for the whole reply. In async code, use `.await` instead.
    pub fn wait(self) -> Result<Reply> {
        let mut reply = Reply::new();
        for event in self.stream()? {
            reply.add(event?);
        }
        Ok(reply)
    }
}

impl IntoFuture for TextRequest {
    type Output = Result<Reply>;
    type IntoFuture = Pin<Box<dyn Future<Output = Self::Output> + Send>>;

    fn into_future(self) -> Self::IntoFuture {
        Box::pin(async move {
            let mut reply = Reply::new();
            let mut events = self.stream()?;
            while let Some(event) = events.recv().await {
                reply.add(event?);
            }
            Ok(reply)
        })
    }
}

impl fmt::Debug for TextRequest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextRequest")
            .field("input", &self.input)
            .field("arguments", &self.arguments)
            .field("tools", &self.tools)
            .field("stop", &self.stop)
            .field("request", &self.request)
            .finish_non_exhaustive()
    }
}
