use std::sync::Arc;
use std::time::Duration;

use tokio::sync::{oneshot, Mutex, Semaphore};
use tracing::{Instrument, Span};

use crate::config::Config;
use crate::model::ExtractionModel;
use crate::protocol::{self, Failure, Request, Response};
use crate::runtime::{Activity, MemoryBudget};

pub struct Scheduler {
    config: Config,
    active: Activity,
    slots: Arc<Semaphore>,
    model: Arc<Mutex<Option<Box<dyn ExtractionModel>>>>,
    rss: MemoryBudget,
}

impl Scheduler {
    pub fn new(config: Config, rss: MemoryBudget) -> Self {
        Self {
            slots: Arc::new(Semaphore::new(config.max_inflight_batches())),
            active: Activity::new(),
            model: Arc::new(Mutex::new(None)),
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
        mut model: tokio::sync::OwnedMutexGuard<Option<Box<dyn ExtractionModel>>>,
        request: Request,
    ) -> Result<Vec<protocol::Output>, Failure> {
        self.rss.check()?;
        if model.is_none() {
            let loaded = self
                .config
                .model()
                .load(self.config.model_dir())
                .map_err(|error| {
                    tracing::warn!(error = %format_args!("{error:#}"), "worker model load failed");
                    Failure::internal()
                })?;
            self.rss.check()?;
            *model = Some(loaded);
        }
        model
            .as_ref()
            .expect("worker loaded model")
            .extract(request, &self.rss)
    }
}

pub fn reply(send: oneshot::Sender<Response>, response: Response) {
    if send.send(response).is_err() {
        tracing::debug!("extraction worker client disconnected before response");
    }
}
