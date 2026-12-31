use super::ToolCall;
use crate::Image;

/// Who wrote a [`Message`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Role {
    /// Whoever built the app. Says how to answer.
    System,
    /// Whoever talks to the model
    User,
    /// The model
    Assistant,
    /// A function that the model asked for
    Tool,
}

impl Role {
    /// The name in chat templates.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
            Self::Tool => "tool",
        }
    }
}

/// A part of a message.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Content {
    /// Any text
    Text(String),
    /// A picture
    Image(Image),
}

/// One message of a chat.
///
/// ```
/// use llm::Message;
///
/// let chat = [
///     Message::system("Answer in one sentence."),
///     Message::user("Why is the sky blue?"),
/// ];
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Message {
    /// Who wrote it
    pub role: Role,
    /// What it says, in order. Most messages have a single text.
    pub content: Vec<Content>,
    /// What the model thought before it answered. Most models only want to see this
    /// while they work with tools, and their chat templates leave it out otherwise.
    pub reasoning: Option<String>,
    /// The functions that the model asked for
    pub tool_calls: Vec<ToolCall>,
    /// Which call this is the result of
    pub tool_call_id: Option<String>,
}

impl Message {
    /// Says how to answer. It is usually the first message.
    pub fn system(text: impl Into<String>) -> Self {
        Self::new(Role::System, text)
    }

    /// A question or a task.
    pub fn user(text: impl Into<String>) -> Self {
        Self::new(Role::User, text)
    }

    /// An earlier answer of the model. [`Reply::message`](crate::Reply::message)
    /// makes one, too.
    pub fn assistant(text: impl Into<String>) -> Self {
        Self::new(Role::Assistant, text)
    }

    /// The result of a call, for the model to read. `id` is [`ToolCall::id`].
    pub fn tool(id: impl Into<String>, result: impl Into<String>) -> Self {
        Self {
            tool_call_id: Some(id.into()),
            ..Self::new(Role::Tool, result)
        }
    }

    /// Adds a picture. It comes before the text, but after earlier pictures, because this is
    /// what most models saw in training. [`content`](Self::content) can have any order.
    pub fn image(mut self, image: Image) -> Self {
        let is_image = |part: &Content| matches!(part, Content::Image(_));
        let place = self
            .content
            .iter()
            .take_while(|part| is_image(part))
            .count();
        self.content.insert(place, Content::Image(image));
        self
    }

    /// A message from anybody.
    pub fn new(role: Role, text: impl Into<String>) -> Self {
        let text = text.into();
        Self {
            role,
            content: if text.is_empty() {
                Vec::new()
            } else {
                vec![Content::Text(text)]
            },
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    /// All of its pictures
    pub(crate) fn images(&self) -> impl Iterator<Item = &Image> {
        self.content.iter().filter_map(|part| match part {
            Content::Image(image) => Some(image),
            Content::Text(_) => None,
        })
    }

    /// All of its text
    pub fn text(&self) -> String {
        let texts = self.content.iter().map(|part| match part {
            Content::Text(text) => text.as_str(),
            Content::Image(_) => "",
        });
        texts.collect()
    }
}

/// All messages of a chat so far. A text is one message from a user.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Messages(pub(crate) Vec<Message>);

impl From<&str> for Messages {
    fn from(text: &str) -> Self {
        Self(vec![Message::user(text)])
    }
}

impl From<String> for Messages {
    fn from(text: String) -> Self {
        Self(vec![Message::user(text)])
    }
}

impl From<&String> for Messages {
    fn from(text: &String) -> Self {
        Self(vec![Message::user(text)])
    }
}

impl From<Message> for Messages {
    fn from(message: Message) -> Self {
        Self(vec![message])
    }
}

impl From<Vec<Message>> for Messages {
    fn from(messages: Vec<Message>) -> Self {
        Self(messages)
    }
}

impl From<&Vec<Message>> for Messages {
    fn from(messages: &Vec<Message>) -> Self {
        Self(messages.clone())
    }
}

impl From<&[Message]> for Messages {
    fn from(messages: &[Message]) -> Self {
        Self(messages.to_vec())
    }
}

impl<const N: usize> From<[Message; N]> for Messages {
    fn from(messages: [Message; N]) -> Self {
        Self(messages.into())
    }
}

impl<const N: usize> From<&[Message; N]> for Messages {
    fn from(messages: &[Message; N]) -> Self {
        Self(messages.to_vec())
    }
}
