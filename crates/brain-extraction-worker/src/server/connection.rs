use std::io;
use std::sync::Arc;

use tokio::io::AsyncWriteExt;
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::UnixStream;
use tokio::sync::{mpsc, oneshot, OwnedSemaphorePermit, Semaphore};

use crate::batching::{reply, Scheduler};
use crate::protocol::{self, Failure, Frame, Response};

struct Pending {
    response: oneshot::Receiver<Response>,
    _window: OwnedSemaphorePermit,
}

pub async fn connection(
    stream: UnixStream,
    scheduler: Arc<Scheduler>,
    max_inflight_batches: usize,
) -> io::Result<()> {
    let (reader, writer) = stream.into_split();
    let (tx, rx) = mpsc::channel(max_inflight_batches);
    tokio::try_join!(
        read_requests(&scheduler, reader, tx, max_inflight_batches),
        write_responses(writer, rx)
    )?;
    Ok(())
}

async fn read_requests(
    scheduler: &Arc<Scheduler>,
    mut reader: OwnedReadHalf,
    pending: mpsc::Sender<Pending>,
    max_inflight_batches: usize,
) -> io::Result<()> {
    let window = Arc::new(Semaphore::new(max_inflight_batches));
    loop {
        let slot = Arc::clone(&window)
            .acquire_owned()
            .await
            .expect("connection window is never closed");
        let Some(frame) = protocol::read_frame(&mut reader).await? else {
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
            Frame::Request(request) => scheduler.submit(request, send),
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
        protocol::write_frame(&mut writer, &response).await?;
    }
    writer.shutdown().await
}
