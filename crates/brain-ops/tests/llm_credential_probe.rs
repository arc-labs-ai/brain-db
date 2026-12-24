//! Stored-credential verification through dispatch and a loopback provider.

#[path = "llm_credential/fixture.rs"]
mod fixture;

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{Duration, Instant};

use brain_llm::EgressPolicy;
use brain_metadata::api_keys::bits;
use brain_protocol::{LlmCredentialVerifyResponse, ResponseBody, VerifyOutcome};
use fixture::{build_ctx, caller, intern, put_with, send, verify_body, KEY, NS};

const TIME_LIMIT: Duration = Duration::from_secs(15);
const PROVIDER_BODY: &str = "provider-private-diagnostic";

struct HttpRequest {
    line: String,
    headers: Vec<String>,
    body: Vec<u8>,
}

impl HttpRequest {
    fn read(stream: &mut TcpStream) -> Self {
        let mut reader = BufReader::new(stream);
        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        assert!(
            !line.is_empty(),
            "provider connection carried no HTTP request"
        );
        let mut headers = Vec::new();
        loop {
            let mut header = String::new();
            assert_ne!(reader.read_line(&mut header).unwrap(), 0);
            if header == "\r\n" {
                break;
            }
            headers.push(header.trim_end().to_owned());
        }
        let mut request = Self {
            line,
            headers,
            body: Vec::new(),
        };
        if let Some(value) = request.header("content-length") {
            request.body.resize(value.parse().unwrap(), 0);
            reader.read_exact(&mut request.body).unwrap();
        }
        request
    }

    fn header(&self, expected: &str) -> Option<&str> {
        self.headers.iter().find_map(|header| {
            let (name, value) = header.split_once(':')?;
            name.eq_ignore_ascii_case(expected).then(|| value.trim())
        })
    }
}

enum Reply {
    Http(u16),
    Models(&'static str),
    Redirect(String),
    DropConnection,
    TlsAlert,
    Stall,
}

impl Reply {
    fn serve(self, stream: &mut TcpStream) -> Option<HttpRequest> {
        if matches!(self, Self::TlsAlert) {
            let mut header = [0; 5];
            stream.read_exact(&mut header).unwrap();
            assert_eq!(header[0], 22, "expected a TLS ClientHello record");
            let length = u16::from_be_bytes([header[3], header[4]]);
            stream
                .read_exact(&mut vec![0; usize::from(length)])
                .unwrap();
            stream.write_all(&[21, 3, 3, 0, 2, 2, 40]).unwrap();
            return None;
        }
        let request = HttpRequest::read(stream);
        let (status, extra, body) = match self {
            Self::Http(status) => (status, String::new(), PROVIDER_BODY),
            Self::Models(body) => (200, String::new(), body),
            Self::Redirect(url) => (307, format!("Location: {url}\r\n"), PROVIDER_BODY),
            Self::DropConnection => return Some(request),
            Self::Stall => {
                assert_eq!(stream.read(&mut [0]).unwrap(), 0, "the probe must cancel");
                return Some(request);
            }
            Self::TlsAlert => unreachable!(),
        };
        write!(
            stream,
            "HTTP/1.1 {status} Response\r\n{extra}Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        Some(request)
    }
}

fn accept(listener: &TcpListener) -> TcpStream {
    let deadline = Instant::now() + TIME_LIMIT;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false).unwrap();
                stream.set_read_timeout(Some(TIME_LIMIT)).unwrap();
                return stream;
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                assert!(Instant::now() < deadline, "expected a provider connection");
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(error) => panic!("provider accept failed: {error}"),
        }
    }
}

fn verify_against(
    scheme: &str,
    dialect: &str,
    replies: Vec<Reply>,
) -> (LlmCredentialVerifyResponse, Vec<HttpRequest>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let base = format!("{scheme}://{}/inference/v1", listener.local_addr().unwrap());
    let provider = std::thread::spawn(move || {
        let requests: Vec<_> = replies
            .into_iter()
            .filter_map(|reply| reply.serve(&mut accept(&listener)))
            .collect();
        (listener, requests)
    });

    let dialect = dialect.to_owned();
    let response = brain_ops::test_support::run_in_glommio(move || async move {
        let (_dir, ctx, metadata) = build_ctx();
        intern(&ctx, &metadata, NS);
        send(
            &ctx,
            caller(NS, bits::FULL),
            put_with(&dialect, "loopback-probe", &base, KEY),
        )
        .await
        .expect("register the fake provider");

        let ResponseBody::LlmCredentialVerify(response) =
            send(&ctx, caller(NS, bits::FULL), verify_body())
                .await
                .expect("verify")
        else {
            panic!("wrong response body");
        };
        response
    });
    let (listener, requests) = provider.join().unwrap();
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    assert_eq!(response.provider, "loopback-probe");
    assert_eq!(response.model, "gpt-4.1-mini");
    assert!(!format!("{response:?}").contains(PROVIDER_BODY));
    assert!(!format!("{response:?}").contains(KEY));
    (response, requests)
}

#[test]
fn stored_credential_verify_reports_every_typed_outcome() {
    assert!(brain_llm::egress::configure(EgressPolicy::Development));

    let redirect = TcpListener::bind("127.0.0.1:0").unwrap();
    redirect.set_nonblocking(true).unwrap();
    let location = format!("http://{}/capture", redirect.local_addr().unwrap());
    for (scheme, replies, expected) in [
        (
            "http",
            vec![Reply::Models(r#"{"data":[{"id":"gpt-4.1-mini"}]}"#)],
            VerifyOutcome::Ok,
        ),
        (
            "http",
            vec![Reply::Http(404), Reply::Http(400)],
            VerifyOutcome::NotFound,
        ),
        (
            "http",
            vec![
                Reply::Models(r#"{"data":[{"id":"other"}],"has_more":true}"#),
                Reply::Http(200),
            ],
            VerifyOutcome::Ok,
        ),
        (
            "http",
            vec![Reply::Http(200), Reply::Http(404)],
            VerifyOutcome::NotFound,
        ),
        ("http", vec![Reply::Http(401)], VerifyOutcome::Unauthorized),
        ("http", vec![Reply::Http(403)], VerifyOutcome::Unauthorized),
        (
            "http",
            vec![Reply::Http(404), Reply::Http(404)],
            VerifyOutcome::NotFound,
        ),
        (
            "http",
            vec![Reply::DropConnection],
            VerifyOutcome::Unreachable,
        ),
        (
            "http",
            vec![Reply::Redirect(location)],
            VerifyOutcome::RefusedByPolicy,
        ),
        ("https", vec![Reply::TlsAlert], VerifyOutcome::TlsError),
        ("http", vec![Reply::Stall], VerifyOutcome::Timeout),
        ("http", vec![Reply::Http(429)], VerifyOutcome::RateLimited),
    ] {
        let expected_requests = replies.len();
        let (response, requests) = verify_against(scheme, "openai", replies);
        assert_eq!(response.outcome, expected);
        assert_eq!(response.detail.is_none(), expected == VerifyOutcome::Ok);
        for request in &requests {
            assert!(request
                .header("authorization")
                .is_some_and(|value| value == format!("Bearer {KEY}")));
        }
        if let Some(request) = requests.first() {
            assert_eq!(request.line.trim_end(), "GET /inference/v1/models HTTP/1.1");
        }
        if expected == VerifyOutcome::NotFound || expected_requests == 2 {
            assert_eq!(requests.len(), 2);
            let request = &requests[1];
            assert_eq!(
                request.line.trim_end(),
                "POST /inference/v1/chat/completions HTTP/1.1"
            );
            let body: serde_json::Value = serde_json::from_slice(&request.body).unwrap();
            assert_eq!(body["model"], "gpt-4.1-mini");
            assert_eq!(body["max_completion_tokens"], 16);
        }
    }
    assert_eq!(
        redirect.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );

    let (response, requests) = verify_against(
        "http",
        "anthropic",
        vec![Reply::Http(405), Reply::Http(200)],
    );
    assert_eq!(response.outcome, VerifyOutcome::Ok);
    for request in &requests {
        assert!(request.header("x-api-key").is_some_and(|key| key == KEY));
        assert_eq!(request.header("anthropic-version"), Some("2023-06-01"));
        assert!(request.header("authorization").is_none());
    }
    assert_eq!(
        requests[0].line.trim_end(),
        "GET /inference/v1/models HTTP/1.1"
    );
    assert_eq!(
        requests[1].line.trim_end(),
        "POST /inference/v1/messages HTTP/1.1"
    );
    let body: serde_json::Value = serde_json::from_slice(&requests[1].body).unwrap();
    assert_eq!(body["model"], "gpt-4.1-mini");
    assert_eq!(body["max_tokens"], 16);
}
