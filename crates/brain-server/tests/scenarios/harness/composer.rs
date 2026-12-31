//! The chat provider a scenario's space composes through: a loopback HTTP
//! endpoint that answers each compose call with its recorded reply.
//! Every reply is a fixture.
//!
//! A follow-up call (the recall of target mentions) is answered with no
//! further facts, so a memory's facts are exactly its recorded composition.
//!
//! A memory composed more than once gets its recorded replies in turn, the
//! last one for every later call. A fact citing `"known": "cite:<property>"`
//! cites the known property of that name the call offered, by its id, as a
//! composer reading the offer would; `null` when the call offered none. A
//! role citing `"known": "cite:<name>"` likewise cites the offered known
//! entity recorded under that name or one it is also called; `null` when the
//! call offered none.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tracing::Instrument;

/// What the provider answers a compose call for one memory.
#[derive(Clone, Debug)]
pub enum Reply {
    /// A compose document: the assistant message carries it as JSON text.
    Document(Value),
    /// An assistant message whose content is this text, verbatim.
    Content(String),
    /// An HTTP error status with an error body and no completion.
    Status(u16),
}

#[derive(Default)]
struct Book {
    replies: HashMap<String, Vec<Reply>>,
    delay: HashMap<String, Duration>,
    calls: HashMap<String, usize>,
    /// The known properties each compose call for a memory text offered,
    /// in call order.
    offers: HashMap<String, Vec<Value>>,
    /// The misfiled action objects each compose call for a memory text named,
    /// in call order.
    misfiled: HashMap<String, Vec<Value>>,
    /// The earlier turns of its session the last compose call offered with
    /// each memory text, as the call wrote them.
    preceding: HashMap<String, Value>,
    unscripted: Vec<String>,
}

impl Book {
    fn next_reply(&mut self, text: &str) -> Option<Reply> {
        let calls = self.calls.entry(text.to_owned()).or_default();
        let turn = *calls;
        *calls += 1;
        self.replies
            .get(text)
            .map(|replies| replies[turn.min(replies.len() - 1)].clone())
    }
}

/// The loopback provider and the replies it holds.
pub struct Composer {
    pub base_url: String,
    book: Arc<Mutex<Book>>,
    listener: tokio::task::JoinHandle<()>,
}

impl Composer {
    pub async fn start() -> Self {
        brain_llm::egress::configure(brain_llm::EgressPolicy::Development);
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind the scenario provider");
        let base_url = format!(
            "http://{}/v1",
            listener.local_addr().expect("provider address")
        );
        let book = Arc::new(Mutex::new(Book::default()));
        let shared = Arc::clone(&book);
        let listener = tokio::spawn(
            async move {
                loop {
                    let (stream, _) = listener.accept().await.expect("accept a provider call");
                    let book = Arc::clone(&shared);
                    tokio::spawn(answer(stream, book).in_current_span());
                }
            }
            .in_current_span(),
        );
        Self {
            base_url,
            book,
            listener,
        }
    }

    /// Records `reply` as the answer to every compose call for `text`.
    pub fn record(&self, text: &str, reply: Reply) {
        self.record_in_turn(text, vec![reply]);
    }

    /// Records `replies` as the answers to the compose calls for `text`, in
    /// turn; the last answers every later call.
    pub fn record_in_turn(&self, text: &str, replies: Vec<Reply>) {
        assert!(!replies.is_empty(), "at least one reply is recorded");
        self.book
            .lock()
            .expect("provider book")
            .replies
            .insert(text.to_owned(), replies);
    }

    /// Assign the same simulated service time to every reply for this memory.
    pub fn delay(&self, text: &str, duration: Duration) {
        self.book
            .lock()
            .expect("provider book")
            .delay
            .insert(text.to_owned(), duration);
    }

    /// The known properties each compose call for `text` offered, in call
    /// order; `Value::Null` for a call that offered none.
    pub fn offers_for(&self, text: &str) -> Vec<Value> {
        self.book
            .lock()
            .expect("provider book")
            .offers
            .get(text)
            .cloned()
            .unwrap_or_default()
    }

    /// The misfiled action objects each compose call for `text` named, in
    /// call order; `Value::Null` for a call that named none.
    pub fn misfiled_for(&self, text: &str) -> Vec<Value> {
        self.book
            .lock()
            .expect("provider book")
            .misfiled
            .get(text)
            .cloned()
            .unwrap_or_default()
    }

    /// Compose calls (follow-ups excluded) and registered user messages for `text` so far.
    pub fn calls_for(&self, text: &str) -> usize {
        self.book
            .lock()
            .expect("provider book")
            .calls
            .get(text)
            .copied()
            .unwrap_or(0)
    }

    /// The earlier turns of its session the last compose call for `text`
    /// offered, as `[{"speaker", "text"}]`; `None` when it offered none.
    pub fn preceding_turns_for(&self, text: &str) -> Option<Value> {
        self.book
            .lock()
            .expect("provider book")
            .preceding
            .get(text)
            .cloned()
    }

    /// Memory texts a compose call named that no reply was recorded for.
    pub fn unscripted(&self) -> Vec<String> {
        self.book.lock().expect("provider book").unscripted.clone()
    }
}

impl Drop for Composer {
    fn drop(&mut self) {
        self.listener.abort();
    }
}

/// One compose call: the memory text, whether it is a follow-up, the
/// earlier turns, known properties and known entities it offered, and the
/// misfiled action objects it named.
struct Call {
    text: String,
    followup: bool,
    preceding: Option<Value>,
    known: Value,
    entities: Value,
    misfiled: Value,
}

/// The compose call a chat request makes.
fn compose_call(request: &Value) -> Option<Call> {
    let parts: Vec<Value> = request["messages"]
        .as_array()?
        .iter()
        .filter_map(|message| serde_json::from_str(message["content"].as_str()?).ok())
        .collect();
    let text = parts.iter().find(|part| part["sentences"].is_array())?["text"].as_str()?;
    let task = parts.iter().find(|part| part["instruction"].is_string())?;
    Some(Call {
        text: text.to_owned(),
        followup: task["target_mentions"].is_array(),
        preceding: task.get("preceding_turns").cloned(),
        known: task.get("known_properties").cloned().unwrap_or(Value::Null),
        entities: task.get("known_entities").cloned().unwrap_or(Value::Null),
        misfiled: task.get("misfiled_objects").cloned().unwrap_or(Value::Null),
    })
}

/// `document` with every fact's `"known": "cite:<property>"` replaced by the
/// id of the offered known property named `<property>`, and every role's
/// `"known": "cite:<name>"` by the id of the offered known entity called
/// `<name>`; null when none was offered.
fn cite_offered(mut document: Value, known: &Value, entities: &Value) -> Value {
    let Some(assertions) = document["assertions"].as_array_mut() else {
        return document;
    };
    for fact in assertions {
        for role in fact["roles"].as_array_mut().into_iter().flatten() {
            let Some(name) = role["known"]
                .as_str()
                .and_then(|key| key.strip_prefix("cite:"))
                .map(str::to_owned)
            else {
                continue;
            };
            let called = |entity: &&Value| {
                entity["name"].as_str() == Some(&name)
                    || entity["also_called"]
                        .as_array()
                        .into_iter()
                        .flatten()
                        .any(|other| other.as_str() == Some(&name))
            };
            role["known"] = entities
                .as_array()
                .into_iter()
                .flatten()
                .find(called)
                .map_or(Value::Null, |entity| entity["id"].clone());
        }
        let Some(property) = fact["property"]["known"]
            .as_str()
            .and_then(|key| key.strip_prefix("cite:"))
            .map(str::to_owned)
        else {
            continue;
        };
        let id = known
            .as_array()
            .into_iter()
            .flatten()
            .find(|cell| cell["property"].as_str() == Some(&property))
            .map_or(Value::Null, |cell| cell["id"].clone());
        fact["property"]["known"] = id;
    }
    document
}

fn empty_document() -> Value {
    json!({"assertions": [], "questions": [], "contrast_questions": [], "names": []})
}

async fn answer(mut stream: TcpStream, book: Arc<Mutex<Book>>) {
    let request = read_request(&mut stream).await;
    let mut delay = Duration::ZERO;
    let reply = match compose_call(&request) {
        Some(Call { followup: true, .. }) => Reply::Document(json!({"assertions": []})),
        Some(Call {
            text,
            preceding,
            known,
            entities,
            misfiled,
            ..
        }) => {
            let mut book = book.lock().expect("provider book");
            delay = book.delay.get(&text).copied().unwrap_or_default();
            match preceding {
                Some(turns) => book.preceding.insert(text.clone(), turns),
                None => book.preceding.remove(&text),
            };
            book.offers
                .entry(text.clone())
                .or_default()
                .push(known.clone());
            book.misfiled
                .entry(text.clone())
                .or_default()
                .push(misfiled);
            match book.next_reply(&text) {
                Some(Reply::Document(document)) => {
                    Reply::Document(cite_offered(document, &known, &entities))
                }
                Some(reply) => reply,
                None => {
                    book.unscripted.push(text);
                    Reply::Document(empty_document())
                }
            }
        }
        None => Reply::Document(empty_document()),
    };
    if !delay.is_zero() {
        tokio::time::sleep(delay).await;
    }
    let (status, body) = match reply {
        Reply::Document(document) => (200, completion(&document.to_string())),
        Reply::Content(content) => (200, completion(&content)),
        Reply::Status(status) => (
            status,
            json!({"error": {"message": "the scenario provider refuses this call", "type": "server_error"}})
                .to_string(),
        ),
    };
    let response = format!(
        "HTTP/1.1 {status} {}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
        if status == 200 { "OK" } else { "Error" },
        body.len()
    );
    // A client that gave up on the call has closed its side; nothing waits
    // on this reply then.
    if stream.write_all(response.as_bytes()).await.is_ok() {
        stream.flush().await.ok();
    }
}

fn completion(content: &str) -> String {
    json!({
        "model": "scenario-chat",
        "choices": [{
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 100, "completion_tokens": 50}
    })
    .to_string()
}

async fn read_request(stream: &mut TcpStream) -> Value {
    let mut reader = BufReader::new(stream);
    let mut line = String::new();
    reader
        .read_line(&mut line)
        .await
        .expect("read the request line");
    let mut length = 0;
    loop {
        line.clear();
        assert_ne!(reader.read_line(&mut line).await.expect("read a header"), 0);
        if line == "\r\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse().expect("numeric content length");
            }
        }
    }
    let mut body = vec![0; length];
    reader
        .read_exact(&mut body)
        .await
        .expect("read the request body");
    serde_json::from_slice(&body).unwrap_or(Value::Null)
}
