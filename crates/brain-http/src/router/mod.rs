//! HTTP request router.
//!
//! Match-based dispatch with exact / prefix / fallback. Matching is a
//! linear scan of the registered specs, so it suits a surface of tens
//! of routes: `brain-server`'s admin surface registers 32 (three
//! public probes plus 29 `/v1/*`). There are no typed extractors and
//! no middleware layers.

use std::future::Future;
use std::pin::Pin;

use http::{Method, Request, Response, StatusCode};

use crate::body::ResponseBody;
use crate::error::status_for_error;
use crate::problem::{method_not_allowed, problem, RequestProblem};

mod matcher;

use matcher::{allowed_methods, match_route, ExactSpec, MatchOutcome, PrefixSpec};

/// A boxed async handler stored inside the router's dispatch table.
/// One per route — exact and prefix lists hold separate `Vec`s so
/// match indices line up.
type BoxedAsyncHandler<B> = Box<
    dyn Fn(
            Request<B>,
        ) -> Pin<Box<dyn Future<Output = crate::Result<Response<ResponseBody>>> + Send>>
        + Send
        + Sync,
>;

/// HTTP request router. Generic over the inbound body type so unit
/// tests can drive routing with synthetic bodies (e.g. `Full<Bytes>`)
/// without spinning up a real listener; the production server uses
/// `hyper::body::Incoming` here.
pub struct Router<B>
where
    B: Send + 'static,
{
    exact_specs: Vec<ExactSpec>,
    exact_handlers: Vec<BoxedAsyncHandler<B>>,
    prefix_specs: Vec<PrefixSpec>,
    prefix_handlers: Vec<BoxedAsyncHandler<B>>,
    fallback: Option<BoxedAsyncHandler<B>>,
}

impl<B> Default for Router<B>
where
    B: Send + 'static,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<B> Router<B>
where
    B: Send + 'static,
{
    /// Construct an empty router. Routes are added via `get` / `post`
    /// / `delete` / `route` / `route_prefix` / `fallback`.
    #[must_use]
    pub fn new() -> Self {
        Self {
            exact_specs: Vec::new(),
            exact_handlers: Vec::new(),
            prefix_specs: Vec::new(),
            prefix_handlers: Vec::new(),
            fallback: None,
        }
    }

    /// Register an exact-match route. `path` must start with `/`.
    ///
    /// # Panics
    ///
    /// Panics in debug builds if `path` does not start with `/`.
    #[must_use]
    pub fn route<H, Fut>(mut self, method: Method, path: &'static str, handler: H) -> Self
    where
        H: Fn(Request<B>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = crate::Result<Response<ResponseBody>>> + Send + 'static,
    {
        debug_assert!(path.starts_with('/'), "exact paths must start with /");
        self.exact_specs.push(ExactSpec { method, path });
        self.exact_handlers.push(wrap(handler));
        self
    }

    /// Register a prefix-match route. `prefix` must start with `/`.
    /// Handlers parse any remaining path segments themselves.
    ///
    /// # Panics
    ///
    /// Panics in debug builds if `prefix` does not start with `/`.
    #[must_use]
    pub fn route_prefix<H, Fut>(mut self, method: Method, prefix: &'static str, handler: H) -> Self
    where
        H: Fn(Request<B>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = crate::Result<Response<ResponseBody>>> + Send + 'static,
    {
        debug_assert!(prefix.starts_with('/'), "prefixes must start with /");
        self.prefix_specs.push(PrefixSpec { method, prefix });
        self.prefix_handlers.push(wrap(handler));
        self
    }

    /// `GET` exact-match shortcut.
    #[must_use]
    pub fn get<H, Fut>(self, path: &'static str, handler: H) -> Self
    where
        H: Fn(Request<B>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = crate::Result<Response<ResponseBody>>> + Send + 'static,
    {
        self.route(Method::GET, path, handler)
    }

    /// `POST` exact-match shortcut.
    #[must_use]
    pub fn post<H, Fut>(self, path: &'static str, handler: H) -> Self
    where
        H: Fn(Request<B>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = crate::Result<Response<ResponseBody>>> + Send + 'static,
    {
        self.route(Method::POST, path, handler)
    }

    /// `DELETE` exact-match shortcut.
    #[must_use]
    pub fn delete<H, Fut>(self, path: &'static str, handler: H) -> Self
    where
        H: Fn(Request<B>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = crate::Result<Response<ResponseBody>>> + Send + 'static,
    {
        self.route(Method::DELETE, path, handler)
    }

    /// Register a fallback handler. Returns 404 when no route matched
    /// (and no method mismatch surfaced 405) and no fallback is set.
    #[must_use]
    pub fn fallback<H, Fut>(mut self, handler: H) -> Self
    where
        H: Fn(Request<B>) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = crate::Result<Response<ResponseBody>>> + Send + 'static,
    {
        self.fallback = Some(wrap(handler));
        self
    }

    /// Dispatch one request. Returns the handler's response, or a
    /// problem 404 / 405 when no route matches.
    ///
    /// Handler errors are mapped to canonical status-code responses
    /// via [`crate::error::status_for_error`]; this method itself
    /// never returns `Err` — the surrounding server can treat its
    /// result as the wire response unconditionally.
    ///
    /// Returns a boxed `Send` future so the surrounding hyper service
    /// is `Send` (required for `tokio::spawn` of the connection task).
    /// The compiler can't infer `Send` through `BoxedAsyncHandler<B>`'s
    /// trait-object call site reliably, so the bound is explicit here.
    pub fn dispatch<'a>(
        &'a self,
        req: Request<B>,
    ) -> Pin<Box<dyn Future<Output = Response<ResponseBody>> + Send + 'a>> {
        self.dispatch_with(req, None)
    }

    /// Dispatch with request correlation on route lookup refusals.
    pub fn dispatch_correlated<'a>(
        &'a self,
        req: Request<B>,
        request_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Response<ResponseBody>> + Send + 'a>> {
        self.dispatch_with(req, Some(request_id))
    }

    fn dispatch_with<'a>(
        &'a self,
        req: Request<B>,
        request_id: Option<&'a str>,
    ) -> Pin<Box<dyn Future<Output = Response<ResponseBody>> + Send + 'a>> {
        Box::pin(async move {
            let method = req.method().clone();
            let path = req.uri().path().to_owned();
            let outcome = match_route(&self.exact_specs, &self.prefix_specs, &method, &path);

            let result = match outcome {
                MatchOutcome::Exact(i) => (self.exact_handlers[i])(req).await,
                MatchOutcome::Prefix(i) => (self.prefix_handlers[i])(req).await,
                MatchOutcome::MethodMismatch => {
                    let allow = allowed_methods(&self.exact_specs, &self.prefix_specs, &path);
                    return match request_id {
                        Some(id) => {
                            RequestProblem::MethodNotAllowed { allow: &allow }.response(&path, id)
                        }
                        None => method_not_allowed(&allow),
                    };
                }
                MatchOutcome::None => match &self.fallback {
                    Some(h) => h(req).await,
                    None => {
                        return match request_id {
                            Some(id) => RequestProblem::NotFound.response(&path, id),
                            None => problem(StatusCode::NOT_FOUND, "no such route"),
                        };
                    }
                },
            };

            match result {
                Ok(resp) => resp,
                Err(e) => error_response(&e),
            }
        })
    }
}

/// Turn a handler error into the wire response.
///
/// The status code comes from [`status_for_error`] (unchanged). The
/// *body* depends on which side of the 4xx/5xx line the error falls on:
///
/// - **4xx (client-actionable):** the error `Display` is echoed to the
///   caller — these messages are written for the client and carry no
///   host internals.
/// - **5xx (internal):** variants like `Io` / `Hyper` / `Http` embed
///   underlying system detail (paths, socket state) in their `Display`,
///   so the real error is logged server-side and the client receives a
///   generic `"internal error"` message instead.
fn error_response(e: &crate::Error) -> Response<ResponseBody> {
    let status = status_for_error(e);
    let message = if status.is_server_error() {
        tracing::warn!(error = %e, status = status.as_u16(), "handler failed");
        "internal error"
    } else {
        &e.to_string()
    };
    problem(status, message)
}

fn wrap<B, H, Fut>(handler: H) -> BoxedAsyncHandler<B>
where
    H: Fn(Request<B>) -> Fut + Send + Sync + 'static,
    Fut: Future<Output = crate::Result<Response<ResponseBody>>> + Send + 'static,
{
    Box::new(move |req| Box::pin(handler(req)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::body::full;
    use bytes::Bytes;
    use http_body_util::{BodyExt, Full};

    async fn ok_handler(_req: Request<Full<Bytes>>) -> crate::Result<Response<ResponseBody>> {
        Ok(Response::builder()
            .status(StatusCode::OK)
            .body(full(Bytes::from_static(b"ok")))
            .unwrap())
    }

    async fn echo_path(req: Request<Full<Bytes>>) -> crate::Result<Response<ResponseBody>> {
        let path = req.uri().path().to_owned();
        Ok(Response::builder()
            .status(StatusCode::OK)
            .body(full(Bytes::from(path)))
            .unwrap())
    }

    fn req(method: Method, path: &'static str) -> Request<Full<Bytes>> {
        Request::builder()
            .method(method)
            .uri(path)
            .body(Full::new(Bytes::new()))
            .unwrap()
    }

    async fn collect(resp: Response<ResponseBody>) -> (StatusCode, Bytes) {
        let status = resp.status();
        let body = resp
            .into_body()
            .collect()
            .await
            .expect("collect")
            .to_bytes();
        (status, body)
    }

    #[tokio::test]
    async fn exact_route_dispatches_to_its_handler() {
        let r = Router::<Full<Bytes>>::new().get("/healthz", ok_handler);
        let (status, body) = collect(r.dispatch(req(Method::GET, "/healthz")).await).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body.as_ref(), b"ok");
    }

    #[tokio::test]
    async fn prefix_dispatch_passes_full_path() {
        let r =
            Router::<Full<Bytes>>::new().route_prefix(Method::POST, "/v1/snapshots/", echo_path);
        let (status, body) = collect(
            r.dispatch(req(Method::POST, "/v1/snapshots/abc/delete"))
                .await,
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body.as_ref(), b"/v1/snapshots/abc/delete");
    }

    #[tokio::test]
    async fn no_route_returns_404() {
        let r = Router::<Full<Bytes>>::new();
        let (status, _) = collect(r.dispatch(req(Method::GET, "/missing")).await).await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn method_mismatch_returns_405() {
        let r = Router::<Full<Bytes>>::new().post("/v1/snap", ok_handler);
        let (status, _) = collect(r.dispatch(req(Method::GET, "/v1/snap")).await).await;
        assert_eq!(status, StatusCode::METHOD_NOT_ALLOWED);
    }

    #[tokio::test]
    async fn fallback_fires_when_no_match() {
        let r = Router::<Full<Bytes>>::new().fallback(ok_handler);
        let (status, body) = collect(r.dispatch(req(Method::GET, "/missing")).await).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body.as_ref(), b"ok");
    }

    #[tokio::test]
    async fn exact_wins_over_prefix() {
        let r = Router::<Full<Bytes>>::new()
            .get("/v1/snap", ok_handler)
            .route_prefix(Method::GET, "/v1/", echo_path);
        let (status, body) = collect(r.dispatch(req(Method::GET, "/v1/snap")).await).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body.as_ref(), b"ok"); // exact handler, not echo
    }

    #[tokio::test]
    async fn handler_error_becomes_status_response() {
        async fn explode(_req: Request<Full<Bytes>>) -> crate::Result<Response<ResponseBody>> {
            Err(crate::Error::Server(StatusCode::SERVICE_UNAVAILABLE))
        }
        let r = Router::<Full<Bytes>>::new().get("/v1/down", explode);
        let (status, body) = collect(r.dispatch(req(Method::GET, "/v1/down")).await).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(body.starts_with(b"{\"type\":\"about:blank\""));
    }

    #[tokio::test]
    async fn internal_error_body_is_generic_and_hides_detail() {
        // An Io error's Display embeds the underlying system message
        // (here a fake host path); it must be logged, not echoed. The
        // status mapping (500) is preserved.
        async fn explode(_req: Request<Full<Bytes>>) -> crate::Result<Response<ResponseBody>> {
            Err(crate::Error::Io(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "EACCES /srv/brain/data/shard-0/wal",
            )))
        }
        let r = Router::<Full<Bytes>>::new().get("/v1/io", explode);
        let (status, body) = collect(r.dispatch(req(Method::GET, "/v1/io")).await).await;
        assert_eq!(status, StatusCode::INTERNAL_SERVER_ERROR);
        let text = std::str::from_utf8(&body).expect("utf8");
        assert!(!text.contains("/srv/brain/data"), "leaked path: {text}");
        assert!(!text.contains("EACCES"), "leaked io detail: {text}");
        assert!(text.contains("\"detail\":\"internal error\""), "{text}");
    }

    #[tokio::test]
    async fn client_error_keeps_actionable_message() {
        // A 4xx error is meant for the caller — its message is echoed
        // verbatim (escaped), not replaced with the generic body.
        async fn explode(_req: Request<Full<Bytes>>) -> crate::Result<Response<ResponseBody>> {
            Err(crate::Error::Upgrade("bad websocket key".to_string()))
        }
        let r = Router::<Full<Bytes>>::new().get("/v1/bad", explode);
        let (status, body) = collect(r.dispatch(req(Method::GET, "/v1/bad")).await).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let text = std::str::from_utf8(&body).expect("utf8");
        assert!(
            text.contains("bad websocket key"),
            "client message dropped: {text}"
        );
        assert!(
            !text.contains("internal error"),
            "client error masked: {text}"
        );
    }

    #[tokio::test]
    async fn handler_error_with_quote_produces_valid_json() {
        // An error Display containing `"` / `\` / newline must stay inside
        // the escaped `detail` string of the problem document.
        async fn explode(_req: Request<Full<Bytes>>) -> crate::Result<Response<ResponseBody>> {
            Err(crate::Error::Upgrade("say \"hi\"\nboom".to_string()))
        }
        let r = Router::<Full<Bytes>>::new().get("/v1/boom", explode);
        let (_status, body) = collect(r.dispatch(req(Method::GET, "/v1/boom")).await).await;
        let text = std::str::from_utf8(&body).expect("utf8");

        let display = crate::Error::Upgrade("say \"hi\"\nboom".to_string()).to_string();
        let detail = display
            .replace('\\', "\\\\")
            .replace('"', "\\\"")
            .replace('\n', "\\n");
        assert!(text.contains(&format!("\"detail\":\"{detail}\"")), "{text}");
        assert_eq!(text.matches('\n').count(), 1, "raw newline leaked: {text}");
    }

    #[tokio::test]
    async fn unmatched_route_is_a_problem_document() {
        let r = Router::<Full<Bytes>>::new();
        let resp = r.dispatch(req(Method::GET, "/missing")).await;
        assert_eq!(resp.headers()["content-type"], "application/problem+json");
        let (_, body) = collect(resp).await;
        assert!(std::str::from_utf8(&body)
            .unwrap()
            .contains("\"status\":404"));
    }

    #[tokio::test]
    async fn method_mismatch_lists_allowed_methods() {
        let r = Router::<Full<Bytes>>::new()
            .post("/v1/snap", ok_handler)
            .delete("/v1/snap", ok_handler);
        let resp = r.dispatch(req(Method::GET, "/v1/snap")).await;
        assert_eq!(resp.status(), StatusCode::METHOD_NOT_ALLOWED);
        assert_eq!(resp.headers()["allow"], "DELETE, POST");
    }
}
