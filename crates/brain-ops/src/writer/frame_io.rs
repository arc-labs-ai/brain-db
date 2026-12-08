use brain_planner::WriterError;

/// Both execution modes keep frame I/O off the task polling `submit`.
#[derive(Clone, Copy)]
pub enum FrameIo {
    Glommio,
    Thread,
}

impl FrameIo {
    pub async fn run<T, F>(self, job: F) -> Result<T, WriterError>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T, WriterError> + Send + 'static,
    {
        match self {
            Self::Glommio => glommio::executor().spawn_blocking(job).await,
            Self::Thread => {
                let (sender, receiver) = tokio::sync::oneshot::channel();
                std::thread::Builder::new()
                    .name("brain-frame-write".into())
                    .spawn(move || {
                        let _ = sender.send(job());
                    })
                    .map_err(|e| WriterError::Internal(format!("frame worker spawn: {e}")))?;
                receiver
                    .await
                    .map_err(|e| WriterError::Internal(format!("frame worker stopped: {e}")))?
            }
        }
    }
}
