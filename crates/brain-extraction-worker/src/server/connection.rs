use std::io;
use std::sync::Arc;

use tokio::io::AsyncWriteExt;
use tokio::net::unix::{OwnedReadHalf, OwnedWriteHalf};
use tokio::net::UnixStream;
use tokio::sync::{mpsc, oneshot, watch, OwnedSemaphorePermit, Semaphore};

use crate::batching::{reply, Scheduler};
use crate::protocol::{self, Failure, Frame, Response};

struct Pending {
    reply: Reply,
    _window: OwnedSemaphorePermit,
}

enum Reply {
    Ping,
    Batch {
        response: oneshot::Receiver<Response>,
        progress: watch::Receiver<()>,
    },
}

pub async fn connection(
    stream: UnixStream,
    scheduler: Arc<Scheduler>,
    max_inflight_batches: usize,
) -> io::Result<()> {
    let (reader, writer) = stream.into_split();
    let (tx, rx) = mpsc::channel(max_inflight_batches);
    tokio::select! {
        result = read_requests(&scheduler, reader, tx, max_inflight_batches) => result,
        result = write_responses(writer, rx) => result,
    }
}

async fn read_requests(
    scheduler: &Arc<Scheduler>,
    mut reader: OwnedReadHalf,
    pending: mpsc::Sender<Pending>,
    max_inflight_batches: usize,
) -> io::Result<()> {
    let window = Arc::new(Semaphore::new(max_inflight_batches));
    loop {
        let Some(frame) = protocol::read_frame(&mut reader).await? else {
            return Ok(());
        };
        let slot = Arc::clone(&window)
            .acquire_owned()
            .await
            .expect("connection window is never closed");
        if matches!(frame, Frame::Ping) {
            pending
                .send(Pending {
                    reply: Reply::Ping,
                    _window: slot,
                })
                .await
                .map_err(io::Error::other)?;
            continue;
        }
        let (send, response) = oneshot::channel();
        let (progress, changes) = watch::channel(());
        pending
            .send(Pending {
                reply: Reply::Batch {
                    response,
                    progress: changes,
                },
                _window: slot,
            })
            .await
            .map_err(io::Error::other)?;
        match frame {
            Frame::Request(request) => scheduler.submit(request, send, progress),
            Frame::Ping => unreachable!("ping handled before batch admission"),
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
    while let Some(Pending { reply, _window }) = pending.recv().await {
        match reply {
            Reply::Ping => writer.write_all(&[0; 4]).await?,
            Reply::Batch {
                mut response,
                mut progress,
            } => {
                let response = loop {
                    tokio::select! {
                        biased;
                        result = &mut response => break result,
                        changed = progress.changed() => {
                            if changed.is_err() {
                                break response.await;
                            }
                            writer.write_all(&[0; 4]).await?;
                        }
                    }
                }
                .map_err(io::Error::other)?;
                protocol::write_frame(&mut writer, &response).await?;
            }
        }
    }
    writer.shutdown().await
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncReadExt;

    #[tokio::test]
    async fn protocol_ping_and_progress_frames_precede_terminal_response() {
        let (local, mut peer) = UnixStream::pair().unwrap();
        let (_, writer) = local.into_split();
        let window = Arc::new(Semaphore::new(2));
        let (pending, receive) = mpsc::channel(2);
        let (finish, response) = oneshot::channel();
        let (signal, progress) = watch::channel(());
        let writer = write_responses(writer, receive);
        let test = async {
            pending
                .send(Pending {
                    reply: Reply::Ping,
                    _window: window.clone().acquire_owned().await.unwrap(),
                })
                .await
                .unwrap();
            pending
                .send(Pending {
                    reply: Reply::Batch { response, progress },
                    _window: window.acquire_owned().await.unwrap(),
                })
                .await
                .unwrap();
            assert_eq!(peer.read_u32().await.unwrap(), 0);
            signal.send_replace(());
            assert_eq!(peer.read_u32().await.unwrap(), 0);
            assert!(finish.send(Response::new(7, Ok(Vec::new()))).is_ok());
            let mut body = vec![0; peer.read_u32().await.unwrap() as usize];
            peer.read_exact(&mut body).await.unwrap();
            let value: serde_json::Value = ciborium::from_reader(body.as_slice()).unwrap();
            assert_eq!(value["ok"]["items"], serde_json::json!([]));
            assert_eq!(value["batch_id"], 7);
            drop(pending);
        };
        let (result, ()) = tokio::time::timeout(std::time::Duration::from_secs(2), async {
            tokio::join!(writer, test)
        })
        .await
        .unwrap();
        result.unwrap();
    }
}
