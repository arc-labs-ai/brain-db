use std::sync::Arc;
use std::time::Duration;

use brain_core::contain;
use tokio::sync::{oneshot, watch, Mutex, Semaphore};
use tracing::{Instrument, Span};

use crate::config::Config;
use crate::model::{BatchProgress, ExtractionModel};
use crate::protocol::{self, Failure, ModelLoadCause, Request, Response};
use crate::runtime::{Activity, MemoryBudget};

enum ModelState {
    Unloaded,
    Loaded(Box<dyn ExtractionModel>),
    Unavailable(Arc<ModelLoadCause>),
}

pub struct Scheduler {
    config: Config,
    active: Activity,
    slots: Arc<Semaphore>,
    model: Arc<Mutex<ModelState>>,
    rss: MemoryBudget,
}

impl Scheduler {
    pub fn new(config: Config, rss: MemoryBudget) -> Self {
        Self {
            slots: Arc::new(Semaphore::new(config.max_inflight_batches())),
            active: Activity::new(),
            model: Arc::new(Mutex::new(ModelState::Unloaded)),
            config,
            rss,
        }
    }

    pub async fn wait_until_idle(&self, timeout: Duration) {
        self.active.wait_until_idle(timeout).await;
    }

    #[cfg(test)]
    pub fn with_test_model(mut self, model: impl ExtractionModel + 'static) -> Self {
        self.model = Arc::new(Mutex::new(ModelState::Loaded(Box::new(model))));
        self
    }

    pub fn submit(
        self: &Arc<Self>,
        request: Request,
        send: oneshot::Sender<Response>,
        progress: watch::Sender<()>,
    ) {
        let batch_id = request.batch_id;
        let deadline = request.deadline();
        let validation = Failure::check_deadline(deadline).and_then(|()| {
            request.validate_for(self.config.model().name(), self.config.batch_max())
        });
        if let Err(error) = validation {
            reply(send, Response::new(batch_id, Err(error)));
            return;
        }
        let active = self.active.begin();
        let worker = Arc::clone(self);
        tokio::spawn(
            async move {
                let slot = tokio::select! {
                    biased;
                    () = progress.closed() => return,
                    () = tokio::time::sleep_until(deadline.into()) => {
                        reply(send, Response::new(batch_id, Err(Failure::overloaded())));
                        return;
                    }
                    slot = Arc::clone(&worker.slots).acquire_owned() => {
                        slot.expect("worker seats remain open")
                    }
                };
                let model = tokio::select! {
                    biased;
                    () = progress.closed() => return,
                    () = tokio::time::sleep_until(deadline.into()) => {
                        reply(send, Response::new(batch_id, Err(Failure::deadline())));
                        return;
                    }
                    model = Arc::clone(&worker.model).lock_owned() => model,
                };
                let span = Span::current();
                rayon::spawn_fifo(move || {
                    let _slot = slot;
                    let _active = active;
                    span.in_scope(|| {
                        let batch_progress = BatchProgress::new(progress);
                        let result = contain(|| worker.run_batch(model, request, &batch_progress))
                            .unwrap_or_else(|panic| {
                                tracing::warn!(error = %panic, "extraction worker batch panicked");
                                Err(Failure::internal())
                            });
                        reply(send, Response::new(batch_id, result));
                    })
                });
            }
            .instrument(tracing::debug_span!("extraction worker batch", batch_id)),
        );
    }

    fn run_batch(
        &self,
        mut model: tokio::sync::OwnedMutexGuard<ModelState>,
        request: Request,
        progress: &BatchProgress,
    ) -> Result<Vec<protocol::Output>, Failure> {
        progress.check_connected()?;
        let deadline = request.deadline();
        Failure::check_deadline(deadline)?;
        if let ModelState::Unavailable(cause) = &*model {
            return Err(Failure::model_unavailable(Arc::clone(cause)));
        }
        self.rss.check()?;
        if matches!(*model, ModelState::Unloaded) {
            let dir = self.config.model_dir();
            match self.config.model().load(dir) {
                Ok(loaded) => {
                    self.rss.check()?;
                    *model = ModelState::Loaded(loaded);
                }
                Err(error) => {
                    let cause = Arc::new(ModelLoadCause {
                        path: dir.display().to_string(),
                        errno: error
                            .downcast_ref::<std::io::Error>()
                            .and_then(std::io::Error::raw_os_error),
                    });
                    tracing::warn!(path = %cause.path, errno = cause.errno, "worker model load failed");
                    *model = ModelState::Unavailable(Arc::clone(&cause));
                    return Err(Failure::model_unavailable(cause));
                }
            }
        }
        progress.check_connected()?;
        Failure::check_deadline(deadline)?;
        match &*model {
            ModelState::Loaded(model) => model.extract(request, &self.rss, progress),
            _ => unreachable!("worker loaded model"),
        }
    }
}

pub fn reply(send: oneshot::Sender<Response>, response: Response) {
    if send.send(response).is_err() {
        tracing::debug!("extraction worker client disconnected before response");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn model_unavailable_reports_unreadable_bundle_path_and_errno() {
        let path = "/dev/null";
        let config = Config::parse(
            [
                "--data-dir",
                "/unused",
                "--model-dir",
                path,
                "--threads",
                "1",
                "--memory-limit-mb",
                "512",
            ]
            .map(Into::into),
        )
        .unwrap();
        let model = config.model().name().to_owned();
        let scheduler = Arc::new(Scheduler::new(config, MemoryBudget::new(512).unwrap()));

        for batch_id in [1, 2] {
            let (send, receive) = oneshot::channel();
            let (progress, _changes) = watch::channel(());
            scheduler.submit(
                Request::fixture(
                    batch_id,
                    model.clone(),
                    vec![protocol::Input {
                        memory_id: [0; 16],
                        text: "Ada".into(),
                        groups: vec![protocol::LabelGroup {
                            group_id: 0,
                            labels: vec![protocol::Label {
                                label_id: 0,
                                prompt: "Person".into(),
                            }],
                        }],
                    }],
                ),
                send,
                progress,
            );
            let response = tokio::time::timeout(Duration::from_secs(5), receive)
                .await
                .unwrap()
                .unwrap();
            let value = serde_json::to_value(response).unwrap();
            assert_eq!(value["batch_id"], batch_id);
            assert_eq!(value["err"]["code"], "model_unavailable");
            assert_eq!(value["err"]["retryable"], false);
            assert_eq!(value["err"]["cause"]["path"], path);
            assert_eq!(value["err"]["cause"]["errno"], libc::ENOTDIR);
        }
    }
}
