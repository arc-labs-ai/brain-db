use std::io::{self, Cursor, Read, Write};
use std::os::unix::net::UnixStream;
use std::path::Path;
use std::process::{Child, Command};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use serde::{Deserialize, Serialize};

const MODEL: &str = "gliner2.5-multi-v1";
const MAX_FRAME: usize = 2 * 1024 * 1024;
const DEADLINE: Duration = Duration::from_secs(120);

#[derive(Serialize)]
struct Request<'a> {
    batch_id: u64,
    model: &'a str,
    labels: &'a [&'a str],
    threshold: f32,
    items: Vec<Input<'a>>,
}

#[derive(Serialize)]
struct Input<'a> {
    #[serde(with = "serde_bytes")]
    memory_id: [u8; 16],
    text: &'a str,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Response {
    batch_id: u64,
    ok: Option<Success>,
    err: Option<Failure>,
}

#[derive(Deserialize)]
struct Success {
    items: Vec<Output>,
}

#[derive(Deserialize)]
struct Failure {
    code: String,
    message: String,
}

#[derive(Deserialize)]
pub struct Output {
    #[serde(with = "serde_bytes")]
    memory_id: [u8; 16],
    pub spans: Vec<Span>,
}

#[derive(Deserialize)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub label: String,
}

pub fn probe(
    binary: &Path,
    bundle: &Path,
    labels: &[&str],
    texts: &[&str],
    threshold: f32,
) -> Result<Vec<Output>> {
    let data = tempfile::tempdir()?;
    let mut child = Command::new(binary)
        .arg("--data-dir")
        .arg(data.path())
        .arg("--model")
        .arg(MODEL)
        .arg("--model-dir")
        .arg(bundle)
        .args(["--threads", "2", "--memory-limit-mb", "2048"])
        .spawn()
        .context("starting extraction parity worker")?;
    let result = connect(&mut child, &data.path().join("run/extraction.sock"))
        .and_then(|stream| exchange(stream, labels, texts, threshold));
    let cleanup = stop(&mut child).context("stopping extraction parity worker");
    match (result, cleanup) {
        (Ok(items), Ok(())) => Ok(items),
        (Err(error), Err(cleanup)) => {
            Err(error.context(format!("worker cleanup also failed: {cleanup:#}")))
        }
        (Err(error), Ok(())) | (Ok(_), Err(error)) => Err(error),
    }
}

fn stop(child: &mut Child) -> io::Result<()> {
    if child.try_wait()?.is_none() {
        child.kill()?;
        child.wait()?;
    }
    Ok(())
}

fn connect(child: &mut Child, socket: &Path) -> Result<UnixStream> {
    let deadline = Instant::now() + DEADLINE;
    loop {
        match UnixStream::connect(socket) {
            Ok(stream) => return Ok(stream),
            Err(error)
                if matches!(
                    error.kind(),
                    io::ErrorKind::NotFound | io::ErrorKind::ConnectionRefused
                ) =>
            {
                if let Some(status) = child.try_wait()? {
                    bail!("extraction parity worker exited during startup: {status}");
                }
                if Instant::now() >= deadline {
                    return Err(error).context("timed out connecting to extraction parity worker");
                }
                thread::sleep(Duration::from_millis(20));
            }
            Err(error) => return Err(error).context("connecting to extraction parity worker"),
        }
    }
}

fn exchange(
    mut stream: UnixStream,
    labels: &[&str],
    texts: &[&str],
    threshold: f32,
) -> Result<Vec<Output>> {
    let deadline = Instant::now() + DEADLINE;
    stream.set_write_timeout(Some(DEADLINE))?;
    let request = Request {
        batch_id: 1,
        model: MODEL,
        labels,
        threshold,
        items: texts
            .iter()
            .enumerate()
            .map(|(index, text)| Input {
                memory_id: (index as u128).to_be_bytes(),
                text,
            })
            .collect(),
    };
    let mut body = Vec::new();
    ciborium::into_writer(&request, &mut body)?;
    ensure!(
        body.len() <= MAX_FRAME,
        "parity request exceeds frame limit"
    );
    stream.write_all(&u32::try_from(body.len())?.to_be_bytes())?;
    stream.write_all(&body)?;
    let mut header = [0; 4];
    let length = loop {
        stream.set_read_timeout(Some(time_left(deadline)?))?;
        stream.read_exact(&mut header)?;
        let length = u32::from_be_bytes(header) as usize;
        if length != 0 {
            break length;
        }
    };
    ensure!(length <= MAX_FRAME, "parity response exceeds frame limit");
    body.resize(length, 0);
    stream.set_read_timeout(Some(time_left(deadline)?))?;
    stream.read_exact(&mut body)?;
    let mut body = Cursor::new(body);
    let response: Response = ciborium::from_reader(&mut body)?;
    ensure!(
        body.position() == length as u64,
        "trailing parity response data"
    );
    ensure!(
        response.batch_id == request.batch_id,
        "unexpected parity response batch ID"
    );
    match (response.ok, response.err) {
        (None, Some(Failure { code, message })) => {
            bail!("extraction parity worker: {code}: {message}")
        }
        (Some(Success { items }), None) => {
            ensure!(
                items.len() == request.items.len()
                    && items
                        .iter()
                        .zip(request.items)
                        .all(|(output, input)| { output.memory_id == input.memory_id }),
                "unexpected parity response items"
            );
            Ok(items)
        }
        _ => bail!("invalid parity response envelope"),
    }
}

fn time_left(deadline: Instant) -> Result<Duration> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|duration| !duration.is_zero())
        .context("extraction parity deadline elapsed")
}
