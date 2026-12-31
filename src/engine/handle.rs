use std::{
    sync::mpsc::Sender,
    thread::{self, JoinHandle},
};

use super::New;

/// Keeps the thread of an engine running.
///
/// The last one waits for the thread. If a program ended while the thread still uses the GPU,
/// the driver would clean up at the same time, and that can crash.
pub(super) struct Handle {
    requests: Option<Sender<New>>,
    thread: Option<JoinHandle<()>>,
}

impl Handle {
    pub fn new(requests: Sender<New>, thread: JoinHandle<()>) -> Self {
        Self {
            requests: Some(requests),
            thread: Some(thread),
        }
    }

    /// Returns whether the engine still takes requests.
    pub fn send(&self, request: New) -> bool {
        let requests = self.requests.as_ref();
        requests.is_some_and(|requests| requests.send(request).is_ok())
    }
}

impl Drop for Handle {
    fn drop(&mut self) {
        // The thread ends when there can be no more requests.
        self.requests = None;
        if let Some(thread) = self.thread.take()
            // Waking up a task can end it, together with its request.
            && thread.thread().id() != thread::current().id()
        {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::{
            Arc,
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        time::Duration,
    };

    use super::*;

    #[test]
    fn the_last_one_waits_for_the_thread() {
        let (requests, receiver) = mpsc::channel::<New>();
        let is_done = Arc::new(AtomicBool::new(false));
        let done = is_done.clone();
        let thread = thread::spawn(move || {
            assert!(receiver.recv().is_err());
            thread::sleep(Duration::from_millis(50));
            done.store(true, Ordering::Relaxed);
        });
        let first = Arc::new(Handle::new(requests, thread));
        let last = first.clone();
        drop(first);
        assert!(!is_done.load(Ordering::Relaxed));
        drop(last);
        assert!(is_done.load(Ordering::Relaxed));
    }

    #[test]
    fn the_thread_does_not_wait_for_itself() {
        let (requests, _receiver) = mpsc::channel::<New>();
        let (give, take) = mpsc::channel::<Handle>();
        let (done, is_done) = mpsc::channel();
        let thread = thread::spawn(move || {
            drop(take.recv());
            done.send(()).unwrap();
        });
        give.send(Handle::new(requests, thread)).unwrap();
        is_done.recv_timeout(Duration::from_secs(10)).unwrap();
    }
}
