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
}

impl Role {
    /// The name in chat templates.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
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
    /// What it says
    pub text: String,
    /// What the model thought before it answered. Most models only want to see this
    /// while they work with tools, and their chat templates leave it out otherwise.
    pub reasoning: Option<String>,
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

    /// A message from anybody.
    pub fn new(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            text: text.into(),
            reasoning: None,
        }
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
