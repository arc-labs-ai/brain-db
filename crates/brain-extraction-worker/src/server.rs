use std::fs::{self, DirBuilder, File, OpenOptions};
use std::io;
use std::os::unix::fs::{DirBuilderExt, FileTypeExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{ensure, Context, Result};
use tokio::io::AsyncWriteExt;
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{mpsc, oneshot, Mutex, OwnedSemaphorePermit, Semaphore};
use tokio::task::JoinSet;
use tracing::{Instrument, Span};

use crate::config::Config;
use crate::idle::Activity;
use crate::ipc::{self, Failure, Frame, Request, Response};
use crate::model::ExtractionModel;
use crate::rss::MemoryBudget;

const MAX_CONNECTIONS: usize = 16;
const MAX_LABELS: usize = 256;
const MAX_LABEL_BYTES: usize = 1024;

pub struct Socket {
    listener: UnixListener,
    path: PathBuf,
    _lock: File,
}

impl Socket {
    pub fn bind(data_dir: &Path) -> Result<Self> {
        let run = data_dir.join("run");
        match DirBuilder::new().mode(0o700).create(&run) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error).context("creating extraction socket directory"),
        }
        let directory = fs::symlink_metadata(&run)?;
        ensure!(
            directory.is_dir() && directory.permissions().mode() & 0o077 == 0,
            "extraction socket directory must be private"
        );
        let lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(run.join("extraction.lock"))?;
        lock.try_lock().context("locking extraction socket")?;
        let path = run.join("extraction.sock");
        match fs::symlink_metadata(&path) {
            Ok(metadata) => {
                ensure!(
                    metadata.file_type().is_socket(),
                    "invalid extraction socket path"
                );
                fs::remove_file(&path)?;
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        let socket = Self {
            listener: UnixListener::bind(&path)?,
            path,
            _lock: lock,
        };
        fs::set_permissions(&socket.path, fs::Permissions::from_mode(0o600))?;
        Ok(socket)
    }
}

impl Drop for Socket {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_file(&self.path) {
            tracing::warn!(%error, "worker socket cleanup failed");
        }
    }
}

pub async fn serve(config: Config, boot_started: std::time::Instant) -> Result<()> {
    let rss = MemoryBudget::new(config.memory_limit_mb)?;
    let socket = Socket::bind(&config.data_dir)?;
    let worker = Arc::new(Worker {
        slots: Arc::new(Semaphore::new(config.max_inflight_batches)),
        active: Activity::new(),
        model: Arc::new(Mutex::new(None)),
        config,
        rss,
    });
    let boot_ms = u64::try_from(boot_started.elapsed().as_millis()).unwrap_or(u64::MAX);
    tracing::info!(
        boot_ms,
        threads = worker.config.threads,
        "extraction worker ready"
    );

    let idle = worker.active.wait_until_idle(worker.config.idle_timeout);
    tokio::pin!(idle);
    let mut connections = JoinSet::new();
    loop {
        tokio::select! {
            biased;
            () = &mut idle => {
                tracing::info!("extraction worker idle exit");
                return Ok(());
            }
            Some(result) = connections.join_next() => {
                match result {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => tracing::debug!(%error, "extraction worker connection closed"),
                    Err(error) => tracing::warn!(%error, "extraction worker connection task failed"),
                }
            }
            stream = socket.listener.accept(), if connections.len() < MAX_CONNECTIONS => {
                let (stream, _) = stream?;
                connections.spawn(Arc::clone(&worker).connection(stream).in_current_span());
            }
        }
    }
}

struct Worker {
    config: Config,
    active: Activity,
    slots: Arc<Semaphore>,
    model: Arc<Mutex<Option<Box<dyn ExtractionModel>>>>,
    rss: MemoryBudget,
}

struct Pending {
    response: oneshot::Receiver<Response>,
    _window: OwnedSemaphorePermit,
}

impl Worker {
    async fn connection(self: Arc<Self>, stream: UnixStream) -> io::Result<()> {
        let (reader, writer) = stream.into_split();
        let (tx, rx) = mpsc::channel(self.config.max_inflight_batches);
        tokio::try_join!(
            self.read_requests(reader, tx),
            Self::write_responses(writer, rx)
        )?;
        Ok(())
    }

    async fn read_requests(
        self: &Arc<Self>,
        mut reader: OwnedReadHalf,
        pending: mpsc::Sender<Pending>,
    ) -> io::Result<()> {
        let window = Arc::new(Semaphore::new(self.config.max_inflight_batches));
        loop {
            let slot = Arc::clone(&window)
                .acquire_owned()
                .await
                .expect("connection window is never closed");
            let Some(frame) = ipc::read_frame(&mut reader).await? else {
                return Ok(());
            };
            let (send, response) = oneshot::channel();
            pending
                .send(Pending {
                    response,
                    _window: slot,
                })
                .await
                .map_err(io::Error::other)?;
            match frame {
                Frame::Request(request) => self.submit(request, send),
                Frame::Invalid { batch_id } => {
                    reply(
                        send,
                        Response::new(batch_id, Err(Failure::bad_request("invalid CBOR request"))),
                    );
                }
            }
        }
    }

    async fn write_responses(
        mut writer: OwnedWriteHalf,
        mut pending: mpsc::Receiver<Pending>,
    ) -> io::Result<()> {
        while let Some(Pending { response, _window }) = pending.recv().await {
            let response = response.await.map_err(io::Error::other)?;
            ipc::write_frame(&mut writer, &response).await?;
        }
        writer.shutdown().await
    }

    fn submit(self: &Arc<Self>, request: Request, send: oneshot::Sender<Response>) {
        let batch_id = request.batch_id;
        if let Err(error) = self.validate(&request) {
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

    fn validate(&self, request: &Request) -> Result<(), Failure> {
        if request.v != ipc::VERSION {
            return Err(Failure::bad_request("unsupported protocol version"));
        }
        if request.model != self.config.model.name() {
            return Err(Failure::bad_request(
                "model does not match the configured extraction model",
            ));
        }
        if request.items.is_empty() || request.items.len() > self.config.batch_max {
            return Err(Failure::bad_request("invalid batch size"));
        }
        if !(0.0..=1.0).contains(&request.threshold) {
            return Err(Failure::bad_request("invalid threshold"));
        }
        if request.labels.len() > MAX_LABELS
            || request
                .labels
                .iter()
                .any(|label| label.trim().is_empty() || label.len() > MAX_LABEL_BYTES)
        {
            return Err(Failure::bad_request("invalid labels"));
        }
        Ok(())
    }

    fn run_batch(
        &self,
        mut model: tokio::sync::OwnedMutexGuard<Option<Box<dyn ExtractionModel>>>,
        request: Request,
    ) -> Result<Vec<ipc::Output>, Failure> {
        self.rss.check()?;
        if model.is_none() {
            let loaded = self
                .config
                .model
                .load(&self.config.model_dir, self.config.weights)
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

fn reply(send: oneshot::Sender<Response>, response: Response) {
    if send.send(response).is_err() {
        tracing::debug!("extraction worker client disconnected before response");
    }
}
