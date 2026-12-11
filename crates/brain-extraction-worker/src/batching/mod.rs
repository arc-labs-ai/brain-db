use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{oneshot, Mutex, Semaphore};
use tracing::{Instrument, Span};

use crate::config::Config;
use crate::model::ExtractionModel;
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

    pub fn submit(self: &Arc<Self>, request: Request, send: oneshot::Sender<Response>) {
        let batch_id = request.batch_id;
        if let Err(error) =
            request.validate_for(self.config.model().name(), self.config.batch_max())
        {
            reply(send, Response::new(batch_id, Err(error)));
            return;
        }
        let Ok(slot) = Arc::clone(&self.slots).try_acquire_owned() else {
            reply(send, Response::new(batch_id, Err(Failure::overloaded())));
            return;
        };
        let active = self.active.begin();
        let worker = Arc::clone(self);
        tokio::spawn(
            async move {
                let model = Arc::clone(&worker.model).lock_owned().await;
                if send.is_closed() {
                    return;
                }
                let span = Span::current();
                rayon::spawn_fifo(move || {
                    span.in_scope(|| {
                        let result = worker.run_batch(model, request);
                        reply(send, Response::new(batch_id, result));
                        drop((active, slot));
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
    ) -> Result<Vec<protocol::Output>, Failure> {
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
        match &*model {
            ModelState::Loaded(model) => model.extract(request, &self.rss),
            _ => unreachable!("worker loaded model"),
        }
    }
}

pub fn reply(send: oneshot::Sender<Response>, response: Response) {
    if send.send(response).is_err() {
        tracing::debug!("extraction worker client disconnected before response");
    }
}
