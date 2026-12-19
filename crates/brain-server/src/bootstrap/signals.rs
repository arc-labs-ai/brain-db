//! Handles process shutdown signals and tracks the current boot phase.
//! The signal listener uses the phase to report when shutdown was requested.

#![cfg(target_os = "linux")]

use std::future::{pending, Future};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use tokio::runtime::Handle;
use tokio::signal::unix::{signal, Signal, SignalKind};

use crate::connection::ShutdownSignal;

/// Boot advances through models, storage, shards, and listeners before serving.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum BootPhase {
    /// Loading the models.
    Models,
    /// Opening credentials, the summarizer, and key sources.
    Storage,
    /// Starting the shards.
    Shards,
    /// Preparing the server listeners.
    Listeners,
    /// The server is ready to serve requests.
    Serving,
}

impl BootPhase {
    /// Returns the snake_case name logged as `phase`.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Models => "models",
            Self::Storage => "storage",
            Self::Shards => "shards",
            Self::Listeners => "listeners",
            Self::Serving => "serving",
        }
    }
}

/// Tracks the current phase shared by the boot thread and the signal listener.
/// The initial phase is [`BootPhase::Models`].
pub struct BootProgress(AtomicU8);

impl BootProgress {
    /// Starts tracking at [`BootPhase::Models`].
    pub fn new() -> Self {
        Self(AtomicU8::new(BootPhase::Models as u8))
    }

    /// Publishes the phase the boot thread is entering.
    pub fn enter(&self, phase: BootPhase) {
        self.0.store(phase as u8, Ordering::Relaxed);
    }

    /// Returns the current boot or serving phase.
    pub fn current(&self) -> BootPhase {
        match self.0.load(Ordering::Relaxed) {
            phase if phase == BootPhase::Models as u8 => BootPhase::Models,
            phase if phase == BootPhase::Storage as u8 => BootPhase::Storage,
            phase if phase == BootPhase::Shards as u8 => BootPhase::Shards,
            phase if phase == BootPhase::Listeners as u8 => BootPhase::Listeners,
            phase if phase == BootPhase::Serving as u8 => BootPhase::Serving,
            _ => unreachable!("boot progress only stores BootPhase discriminants"),
        }
    }
}

impl Default for BootProgress {
    /// Starts tracking at [`BootPhase::Models`].
    fn default() -> Self {
        Self::new()
    }
}

/// A shared process stop request and its start time.
pub struct Shutdown {
    signal: ShutdownSignal,
    started: Arc<OnceLock<Instant>>,
}

impl Shutdown {
    /// Returns a cloned receiver that observes the same stop request.
    pub fn signal(&self) -> ShutdownSignal {
        self.signal.clone()
    }

    /// Returns true once the listener has received a shutdown signal.
    pub fn is_requested(&self) -> bool {
        self.signal.is_signalled()
    }

    /// Waits for the stop request and resolves immediately if it is already set.
    pub async fn requested(&self) {
        self.signal().recv().await;
    }

    /// Returns the recorded stop instant. If the listener has yet to record it,
    /// the first call sets the instant for all callers.
    pub fn started_at(&self) -> Instant {
        *self.started.get_or_init(Instant::now)
    }

    #[cfg(test)]
    fn from_channel() -> (crate::connection::ShutdownTrigger, Self) {
        let (trigger, signal) = ShutdownSignal::channel();
        let shutdown = Self {
            signal,
            started: Arc::new(OnceLock::new()),
        };
        (trigger, shutdown)
    }
}

/// Starts the shutdown listener on the supplied runtime.
///
/// Attempts both registrations before returning. The listener waits on any
/// successfully registered streams.
///
/// The first signal produces one INFO `shutdown requested` event with `signal`
/// and the `phase` observed on receipt. The task records the stop instant and
/// triggers shutdown.
pub fn install(handle: &Handle, progress: Arc<BootProgress>) -> Shutdown {
    let (trigger, shutdown_signal) = ShutdownSignal::channel();
    let started = Arc::new(OnceLock::new());
    let shutdown = Shutdown {
        signal: shutdown_signal,
        started: Arc::clone(&started),
    };
    let (sigint, sigterm) = {
        let _runtime = handle.enter();
        (
            signal(SignalKind::interrupt()),
            signal(SignalKind::terminate()),
        )
    };
    let (mut sigint, mut sigterm) = match (sigint, sigterm) {
        (Ok(sigint), Ok(sigterm)) => (Some(sigint), Some(sigterm)),
        (Err(error), Ok(sigterm)) => {
            tracing::warn!(signal = "SIGINT", error = %error, "signal handler not installed");
            (None, Some(sigterm))
        }
        (Ok(sigint), Err(error)) => {
            tracing::warn!(signal = "SIGTERM", error = %error, "signal handler not installed");
            (Some(sigint), None)
        }
        (Err(sigint_error), Err(sigterm_error)) => {
            tracing::error!(
                sigint_error = %sigint_error,
                sigterm_error = %sigterm_error,
                "no shutdown signal handler installed"
            );
            (None, None)
        }
    };

    handle.spawn(async move {
        let Some(signal) = receive_signal(
            sigint.as_mut().map(Signal::recv),
            sigterm.as_mut().map(Signal::recv),
        )
        .await
        else {
            // Keep the shutdown channel open when no signal stream can deliver.
            pending::<()>().await;
            return;
        };
        tracing::info!(
            signal,
            phase = progress.current().as_str(),
            "shutdown requested"
        );
        started.get_or_init(Instant::now);
        trigger.signal();
    });
    shutdown
}

async fn receive_signal(
    sigint: Option<impl Future<Output = Option<()>>>,
    sigterm: Option<impl Future<Output = Option<()>>>,
) -> Option<&'static str> {
    match (sigint, sigterm) {
        (Some(sigint), Some(sigterm)) => tokio::select! {
            Some(()) = sigint => Some("SIGINT"),
            Some(()) = sigterm => Some("SIGTERM"),
            else => None,
        },
        (Some(sigint), None) => sigint.await.map(|()| "SIGINT"),
        (None, Some(sigterm)) => sigterm.await.map(|()| "SIGTERM"),
        (None, None) => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::{ready, Ready};

    fn absent() -> Option<Ready<Option<()>>> {
        None
    }

    #[tokio::test]
    async fn receive_signal_selects_from_registered_streams() {
        assert_eq!(
            receive_signal(Some(ready(Some(()))), Some(pending())).await,
            Some("SIGINT")
        );
        assert_eq!(
            receive_signal(Some(pending()), Some(ready(Some(())))).await,
            Some("SIGTERM")
        );
        assert_eq!(
            receive_signal(Some(ready(Some(()))), absent()).await,
            Some("SIGINT")
        );
        assert_eq!(
            receive_signal(absent(), Some(ready(Some(())))).await,
            Some("SIGTERM")
        );
        assert_eq!(receive_signal(absent(), absent()).await, None);
    }

    #[test]
    fn boot_progress_round_trips_phases() {
        let progress = BootProgress::new();
        assert_eq!(progress.current(), BootPhase::Models);

        for (phase, name) in [
            (BootPhase::Storage, "storage"),
            (BootPhase::Shards, "shards"),
            (BootPhase::Listeners, "listeners"),
            (BootPhase::Serving, "serving"),
            (BootPhase::Models, "models"),
        ] {
            progress.enter(phase);
            assert_eq!(progress.current(), phase);
            assert_eq!(phase.as_str(), name);
        }
    }

    #[test]
    fn shutdown_observes_trigger_and_keeps_start_time() {
        let (trigger, shutdown) = Shutdown::from_channel();
        assert!(!shutdown.is_requested());

        trigger.signal();
        assert!(shutdown.is_requested());
        assert_eq!(shutdown.started_at(), shutdown.started_at());
    }
}
