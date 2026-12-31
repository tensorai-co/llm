use std::{
    collections::VecDeque,
    future::poll_fn,
    sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError},
    task::{Poll, Waker},
};

use super::handle::Handle;
use crate::{Error, Result};

/// Why a request ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Finish {
    /// The model wrote one of the tokens in [`Request::stop`](crate::Request::stop).
    Stop,
    /// It has as many tokens as it can have.
    Length,
}

#[derive(Default)]
struct State {
    tokens: VecDeque<u32>,
    end: Option<Result<Finish, String>>,
    waker: Option<Waker>,
}

/// What a [`Writer`] and a [`Generation`] share.
#[derive(Default)]
struct Queue {
    state: Mutex<State>,
    changed: Condvar,
}

impl Queue {
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The engine's end of a [`Generation`].
pub(super) struct Writer {
    queue: Arc<Queue>,
    is_done: bool,
}

impl Writer {
    pub fn token(&self, token: u32) {
        self.push(Some(token), None);
    }

    pub fn end(mut self, end: Result<Finish, String>) {
        self.is_done = true;
        self.push(None, Some(end));
    }

    /// Whether nobody will read it.
    pub fn is_abandoned(&self) -> bool {
        Arc::strong_count(&self.queue) == 1
    }

    fn push(&self, token: Option<u32>, end: Option<Result<Finish, String>>) {
        let mut state = self.queue.lock();
        state.tokens.extend(token);
        if end.is_some() {
            state.end = end;
        }
        let waker = state.waker.take();
        drop(state);
        self.queue.changed.notify_one();
        if let Some(waker) = waker {
            waker.wake();
        }
    }
}

impl Drop for Writer {
    /// Nobody should wait for an engine that is gone.
    fn drop(&mut self) {
        if !self.is_done {
            self.push(None, Some(Err("the engine has stopped".into())));
        }
    }
}

/// The new tokens of one request, as they are written.
///
/// It is an iterator that waits for each token. In async code, use
/// [`recv`](Self::recv) instead. Dropping it cancels the request.
#[must_use = "dropping this cancels the request"]
pub struct Generation {
    // This goes first, so that the engine knows that nobody will read it.
    queue: Arc<Queue>,
    finish: Option<Finish>,
    is_done: bool,
    _engine: Option<Arc<Handle>>,
}

/// Everything that a request has written.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Output {
    /// The new tokens, without the prompt
    pub tokens: Vec<u32>,
    /// Why it ended
    pub finish: Finish,
}

impl Generation {
    /// Both ends of a new one.
    pub(super) fn new(engine: Option<Arc<Handle>>) -> (Writer, Self) {
        let queue = Arc::new(Queue::default());
        let writer = Writer {
            queue: queue.clone(),
            is_done: false,
        };
        let generation = Self {
            queue,
            finish: None,
            is_done: false,
            _engine: engine,
        };
        (writer, generation)
    }

    /// Why it ended, after the last token.
    pub fn finish(&self) -> Option<Finish> {
        self.finish
    }

    /// Waits for all tokens.
    pub fn wait(mut self) -> Result<Output> {
        let tokens = self.by_ref().collect::<Result<_>>()?;
        self.output(tokens)
    }

    /// The next token, or `None` after the last one. This works with any async
    /// runtime.
    pub async fn recv(&mut self) -> Option<Result<u32>> {
        poll_fn(|context| {
            let queue = self.queue.clone();
            let mut state = queue.lock();
            match self.take(&mut state) {
                Some(next) => Poll::Ready(next),
                None => {
                    state.waker = Some(context.waker().clone());
                    Poll::Pending
                }
            }
        })
        .await
    }

    /// The same as [`wait`](Self::wait), for async code.
    pub async fn collect_all(mut self) -> Result<Output> {
        let mut tokens = Vec::new();
        while let Some(token) = self.recv().await {
            tokens.push(token?);
        }
        self.output(tokens)
    }

    fn output(&self, tokens: Vec<u32>) -> Result<Output> {
        let stopped = || Error::Engine("the request has already ended".into());
        let finish = self.finish.ok_or_else(stopped)?;
        Ok(Output { tokens, finish })
    }

    /// What is next, or `None` if that is not known yet.
    fn take(&mut self, state: &mut State) -> Option<Option<Result<u32>>> {
        if let Some(token) = state.tokens.pop_front() {
            return Some(Some(Ok(token)));
        }
        if self.is_done {
            return Some(None);
        }
        let end = state.end.take()?;
        self.is_done = true;
        Some(match end {
            Ok(finish) => {
                self.finish = Some(finish);
                None
            }
            Err(message) => Some(Err(Error::Engine(message))),
        })
    }
}

impl Iterator for Generation {
    type Item = Result<u32>;

    fn next(&mut self) -> Option<Self::Item> {
        let queue = self.queue.clone();
        let mut state = queue.lock();
        loop {
            if let Some(next) = self.take(&mut state) {
                return next;
            }
            let wait = queue.changed.wait(state);
            state = wait.unwrap_or_else(PoisonError::into_inner);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ends_when_the_engine_is_gone() {
        let (writer, mut generation) = Generation::new(None);
        let reader = std::thread::spawn(move || {
            assert_eq!(generation.next().unwrap().unwrap(), 5);
            assert!(matches!(generation.next(), Some(Err(Error::Engine(_)))));
            assert!(generation.next().is_none());
        });
        writer.token(5);
        drop(writer);
        reader.join().unwrap();
    }

    #[test]
    fn knows_when_nobody_reads() {
        let (writer, generation) = Generation::new(None);
        assert!(!writer.is_abandoned());
        drop(generation);
        assert!(writer.is_abandoned());
        writer.end(Ok(Finish::Stop));
    }
}
