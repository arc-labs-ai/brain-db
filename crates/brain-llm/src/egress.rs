//! Destination checks for credential-bearing provider requests.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use parking_lot::Mutex;
use tokio::sync::Notify;
use tokio::time::Instant;

/// Startup-selected policy for tenant provider destinations.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum EgressPolicy {
    #[default]
    Hosted,
    Development,
}

/// A policy refusal contains no submitted URL, credentials, or resolved address.
#[derive(thiserror::Error, Clone, Copy, Debug, Eq, PartialEq)]
pub enum EgressDenied {
    #[error("enter an absolute provider API URL")]
    Malformed,
    #[error("the provider API URL must use an allowed scheme")]
    Scheme,
    #[error("the provider API URL must omit user credentials")]
    Userinfo,
    #[error("the provider API URL must omit its fragment")]
    Fragment,
    #[error("the provider API URL must omit its query")]
    Query,
    #[error("loopback provider destinations are disabled")]
    Loopback,
    #[error("private provider destinations are disabled")]
    Private,
    #[error("link-local provider destinations are prohibited")]
    LinkLocal,
    #[error("shared-address provider destinations are prohibited")]
    Cgnat,
    #[error("multicast provider destinations are prohibited")]
    Multicast,
    #[error("unspecified provider destinations are prohibited")]
    Unspecified,
    #[error("cloud metadata provider destinations are prohibited")]
    Metadata,
    #[error("no address a tenant endpoint may be reached at")]
    NoAddress,
}

impl EgressPolicy {
    /// Validate and parse an absolute HTTP(S) provider URL.
    ///
    /// # Errors
    /// Returns the first violated shape or destination rule.
    pub fn parse_url(self, input: &str) -> Result<reqwest::Url, EgressDenied> {
        let input = input.trim();
        let (scheme, rest) = input.split_once("://").ok_or(EgressDenied::Malformed)?;
        // protocol-token: URL scheme or special-use DNS label (RFC 6761)
        if !(scheme.eq_ignore_ascii_case("https")
            // protocol-token: URL scheme or special-use DNS label (RFC 6761)
            || self == Self::Development && scheme.eq_ignore_ascii_case("http"))
        {
            return Err(EgressDenied::Scheme);
        }
        let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
        if authority.contains('@') {
            return Err(EgressDenied::Userinfo);
        }
        if authority.is_empty()
            || input.contains('\\')
            || input
                .chars()
                .any(|ch| ch.is_control() || ch.is_whitespace())
        {
            return Err(EgressDenied::Malformed);
        }
        let mut parsed = reqwest::Url::parse(input).map_err(|_| EgressDenied::Malformed)?;
        if parsed.fragment().is_some() {
            return Err(EgressDenied::Fragment);
        }
        if parsed.query().is_some() {
            return Err(EgressDenied::Query);
        }
        let host = parsed.host_str().ok_or(EgressDenied::Malformed)?;
        self.check_host(host)?;
        if let Some(domain) = host.strip_suffix('.') {
            if domain.is_empty() || domain.ends_with('.') {
                return Err(EgressDenied::Malformed);
            }
            let domain = domain.to_owned();
            parsed
                .set_host(Some(&domain))
                .map_err(|_| EgressDenied::Malformed)?;
        }
        Ok(parsed)
    }

    fn check_domain(self, host: &str) -> Result<(), EgressDenied> {
        let final_label = host
            .trim_end_matches('.')
            .rsplit('.')
            .next()
            .unwrap_or_default();
        // protocol-token: URL scheme or special-use DNS label (RFC 6761)
        if final_label.eq_ignore_ascii_case("local") {
            return Err(EgressDenied::Multicast);
        }
        // protocol-token: URL scheme or special-use DNS label (RFC 6761)
        if self == Self::Hosted && final_label.eq_ignore_ascii_case("localhost") {
            return Err(EgressDenied::Loopback);
        }
        Ok(())
    }

    fn check_host(self, host: &str) -> Result<(), EgressDenied> {
        let literal = host.trim_start_matches('[').trim_end_matches(']');
        match literal.parse() {
            Ok(addr) => self.check(addr),
            Err(_) => self.check_domain(host),
        }
    }

    /// Check a parsed literal or a connector DNS answer against the same rules.
    ///
    /// # Errors
    /// Returns the address class refused by the policy.
    pub fn check(self, addr: IpAddr) -> Result<(), EgressDenied> {
        use EgressDenied as Denied;
        let denied = match addr.to_canonical() {
            IpAddr::V4(ip) => match ip.octets() {
                [169, 254, 169, 254] | [100, 100, 100, 200] => Some(Denied::Metadata),
                [127, ..] => Some(Denied::Loopback),
                [10, ..] | [172, 16..=31, ..] | [192, 168, ..] => Some(Denied::Private),
                [169, 254, ..] => Some(Denied::LinkLocal),
                [100, 64..=127, ..] => Some(Denied::Cgnat),
                [224..=239, ..] => Some(Denied::Multicast),
                [0, ..] => Some(Denied::Unspecified),
                _ if ip == Ipv4Addr::BROADCAST => Some(Denied::LinkLocal),
                _ => None,
            },
            IpAddr::V6(ip) => match ip.segments() {
                [0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254] => Some(Denied::Metadata),
                [0, 0, 0, 0, 0, 0, 0, 1] => Some(Denied::Loopback),
                [0, 0, 0, 0, 0, 0, ..] => Some(Denied::Unspecified),
                _ if ip.is_unique_local() => Some(Denied::Private),
                _ if ip.is_unicast_link_local() => Some(Denied::LinkLocal),
                _ if ip.is_multicast() => Some(Denied::Multicast),
                _ => None,
            },
        };
        match denied {
            Some(Denied::Loopback | Denied::Private) if self == Self::Development => Ok(()),
            Some(denied) => Err(denied),
            None => Ok(()),
        }
    }

    fn check_resolved(
        self,
        addresses: Vec<SocketAddr>,
    ) -> Result<reqwest::dns::Addrs, EgressDenied> {
        if addresses.is_empty() {
            return Err(EgressDenied::NoAddress);
        }
        for address in &addresses {
            self.check(address.ip())?;
        }
        Ok(Box::new(addresses.into_iter()))
    }
}

static POLICY: OnceLock<EgressPolicy> = OnceLock::new();

/// Install the startup policy before building any provider clients. First call wins.
pub fn configure(policy: EgressPolicy) -> bool {
    POLICY.set(policy).is_ok()
}

/// The installed policy, with hosted mode as the default.
pub fn global() -> EgressPolicy {
    POLICY.get().copied().unwrap_or_default()
}

#[cfg(test)]
pub fn enable_test_development() {
    configure(EgressPolicy::Development);
}

/// Provider TCP/TLS connect timeout.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Checks all DNS answers used for a new connection.
#[derive(Debug)]
pub struct EgressResolver {
    policy: EgressPolicy,
}

impl EgressResolver {
    #[must_use]
    pub const fn new(policy: EgressPolicy) -> Self {
        Self { policy }
    }
}

async fn system_lookup(host: String) -> std::io::Result<Vec<SocketAddr>> {
    Ok(tokio::net::lookup_host((host.as_str(), 0)).await?.collect())
}

async fn resolve_permitted(
    policy: EgressPolicy,
    host: String,
    lookup: impl AsyncFnOnce(String) -> std::io::Result<Vec<SocketAddr>>,
) -> Result<reqwest::dns::Addrs, Box<dyn std::error::Error + Send + Sync>> {
    policy.check_domain(&host)?;
    Ok(policy.check_resolved(lookup(host).await?)?)
}

impl reqwest::dns::Resolve for EgressResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        Box::pin(resolve_permitted(
            self.policy,
            name.as_str().to_owned(),
            system_lookup,
        ))
    }
}

pub const DEFAULT_POOL_IDLE_TIMEOUT_SECS: u32 = 90;

static HTTP: OnceLock<Result<reqwest::Client, reqwest::Error>> = OnceLock::new();
static ORIGINS: OnceLock<Origins> = OnceLock::new();

/// Install the shared provider client after the egress policy and machine bounds.
pub fn configure_http(idle_secs: std::num::NonZeroU32) -> Result<(), &'static reqwest::Error> {
    let idle = Duration::from_secs(u64::from(idle_secs.get()));
    let bounds = brain_core::bounds::active();
    ORIGINS.get_or_init(|| Origins::new(bounds.provider_transports_max, idle));
    shared_http(idle).as_ref().map(|_| ())
}

fn shared_http(idle: Duration) -> &'static Result<reqwest::Client, reqwest::Error> {
    HTTP.get_or_init(|| {
        build_pooled_client(
            global(),
            brain_core::bounds::SOCKETS_PER_PROVIDER_TRANSPORT,
            idle,
        )
    })
}

/// Every adapter clones the same credential-free client.
#[must_use]
pub fn client() -> reqwest::Client {
    shared_http(Duration::from_secs(u64::from(
        DEFAULT_POOL_IDLE_TIMEOUT_SECS,
    )))
    .as_ref()
    .expect("provider HTTP client initialized")
    .clone()
}

struct Origins {
    max: usize,
    retention: Duration,
    entries: Mutex<HashMap<reqwest::Url, Origin>>,
    changed: Notify,
}

struct Origin {
    active: usize,
    since_idle: Instant,
}

pub struct OriginPermit<'a> {
    origins: &'a Origins,
    origin: reqwest::Url,
}

impl Origins {
    fn new(max: usize, idle: Duration) -> Self {
        Self {
            max,
            // The pool sweeps every idle interval. Reserve the authority
            // through one full sweep after its last socket can expire.
            retention: idle.saturating_mul(2),
            entries: Mutex::new(HashMap::with_capacity(max)),
            changed: Notify::new(),
        }
    }

    async fn reserve(&self, origin: reqwest::Url) -> OriginPermit<'_> {
        loop {
            let wake = self.changed.notified();
            let mut wake = std::pin::pin!(wake);
            wake.as_mut().enable();
            let until = {
                let mut entries = self.entries.lock();
                let now = Instant::now();
                if let Some(entry) = entries.get_mut(&origin) {
                    entry.active += 1;
                    return OriginPermit {
                        origins: self,
                        origin,
                    };
                }
                if entries.len() == self.max {
                    entries.retain(|_, entry| {
                        entry.active != 0 || entry.since_idle.elapsed() < self.retention
                    });
                }
                if entries.len() < self.max {
                    entries.insert(
                        origin.clone(),
                        Origin {
                            active: 1,
                            since_idle: now,
                        },
                    );
                    return OriginPermit {
                        origins: self,
                        origin,
                    };
                }
                entries
                    .values()
                    .filter(|entry| entry.active == 0)
                    .filter_map(|entry| entry.since_idle.checked_add(self.retention))
                    .min()
            };
            if let Some(until) = until {
                tokio::select! {
                    _ = &mut wake => {}
                    _ = tokio::time::sleep_until(until) => {}
                }
            } else {
                wake.await;
            }
        }
    }
}

impl Drop for OriginPermit<'_> {
    fn drop(&mut self) {
        let mut entries = self.origins.entries.lock();
        let entry = entries
            .get_mut(&self.origin)
            .expect("active provider origin");
        entry.active -= 1;
        if entry.active == 0 {
            entry.since_idle = Instant::now();
            self.origins.changed.notify_waiters();
        }
    }
}

/// Keep the request's authority admitted through the last response read.
pub async fn reserve_origin(url: &reqwest::Url) -> OriginPermit<'static> {
    let mut origin = url.clone();
    let _ = origin.set_username("");
    let _ = origin.set_password(None);
    origin.set_path("/");
    origin.set_query(None);
    origin.set_fragment(None);
    let origins = ORIGINS.get_or_init(|| {
        Origins::new(
            brain_core::bounds::MAX_PROVIDER_TRANSPORTS,
            Duration::from_secs(u64::from(DEFAULT_POOL_IDLE_TIMEOUT_SECS)),
        )
    });
    origins.reserve(origin).await
}

/// The same client over a given policy.
///
/// Three things hold for every request it carries:
///
/// - **Each address is judged as the connection is made**, by `policy`, so a
///   name that resolves to a refused address is refused however it was
///   registered.
/// - **No proxy environment variable is read.** An `HTTP_PROXY` an attacker
///   can set would route a tenant's credential to a host of its choosing.
/// - **A redirect is not followed.** Following one would re-send the request,
///   and the credential header with it, to whatever host the `Location` named
///   — a host no policy judged.
///
/// Never widen this with `reqwest`'s own `resolve` or `resolve_to_addrs`
/// overrides: they take precedence over this resolver and would reach an
/// address no rule saw.
#[must_use]
pub fn client_over(policy: EgressPolicy) -> reqwest::Client {
    pooled_client_over(policy, brain_core::bounds::SOCKETS_PER_PROVIDER_TRANSPORT)
}

/// The same client, keeping at most `idle_per_host` connections warm per host
/// between requests.
///
/// Every rule on [`client_over`] holds unchanged: the address is judged as the
/// connection is made, no proxy environment variable is read, and a redirect
/// is not followed. Only how many idle sockets the pool retains differs.
#[must_use]
pub fn pooled_client_over(policy: EgressPolicy, idle_per_host: usize) -> reqwest::Client {
    build_pooled_client(
        policy,
        idle_per_host,
        Duration::from_secs(u64::from(DEFAULT_POOL_IDLE_TIMEOUT_SECS)),
    )
    .expect("provider HTTP client initialized")
}

fn build_pooled_client(
    policy: EgressPolicy,
    idle_per_host: usize,
    idle_timeout: Duration,
) -> Result<reqwest::Client, reqwest::Error> {
    reqwest::Client::builder()
        .dns_resolver(Arc::new(EgressResolver::new(policy)))
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(CONNECT_TIMEOUT)
        .pool_max_idle_per_host(idle_per_host)
        .pool_idle_timeout(idle_timeout)
        .build()
}

/// The process-wide-policy client, keeping at most `idle_per_host` connections
/// warm per host.
#[must_use]
pub fn pooled_client(idle_per_host: usize) -> reqwest::Client {
    pooled_client_over(global(), idle_per_host)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(start_paused = true)]
    async fn active_authorities_share_a_slot_and_idle_authorities_yield_after_the_sweep() {
        let origins = Origins::new(1, Duration::from_secs(2));
        let first = reqwest::Url::parse("https://one.test").unwrap();
        let other = reqwest::Url::parse("https://two.test").unwrap();
        let one = origins.reserve(first.clone()).await;
        let two = origins.reserve(first).await;
        let waiting = origins.reserve(other);
        let mut waiting = std::pin::pin!(waiting);
        assert!(tokio::time::timeout(Duration::from_secs(1), &mut waiting)
            .await
            .is_err());
        drop(one);
        assert!(tokio::time::timeout(Duration::from_secs(1), &mut waiting)
            .await
            .is_err());
        drop(two);
        assert!(tokio::time::timeout(Duration::from_secs(3), &mut waiting)
            .await
            .is_err());
        let _other = tokio::time::timeout(Duration::from_secs(2), &mut waiting)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn dns_rechecks_every_answer_before_connecting() {
        let host = "provider.example".to_owned();
        let policy = EgressPolicy::Hosted;
        policy.parse_url("https://provider.example/v1").unwrap();
        let public = "8.8.8.8:0".parse().unwrap();
        let private = "10.0.0.1:0".parse().unwrap();
        let addrs = resolve_permitted(policy, host.clone(), async |_| Ok(vec![public]))
            .await
            .unwrap();
        assert_eq!(addrs.collect::<Vec<_>>(), [public]);
        for answer in [vec![private], vec![public, private]] {
            let denied = resolve_permitted(policy, host.clone(), async |_| Ok(answer))
                .await
                .err()
                .expect("a refused answer denies the new connection");
            assert_eq!(denied.downcast_ref(), Some(&EgressDenied::Private));
        }
    }

    #[tokio::test]
    async fn pooled_dns_connector_refuses_localhost_before_connecting() {
        let http = pooled_client_over(EgressPolicy::Hosted, 4);
        let error = http
            .get("https://localhost:1/v1/models")
            .send()
            .await
            .unwrap_err();
        let mut cause: Option<&(dyn std::error::Error + 'static)> = Some(&error);
        while let Some(next) = cause {
            if next.downcast_ref::<EgressDenied>() == Some(&EgressDenied::Loopback) {
                return;
            }
            cause = next.source();
        }
        panic!("missing DNS policy refusal: {error}");
    }

    #[tokio::test]
    async fn pooled_client_does_not_follow_redirects() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let first = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let redirected = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let first_addr = first.local_addr().unwrap();
        let location = redirected.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut stream, _) = first.accept().await.unwrap();
            let mut request = [0; 1024];
            assert_ne!(stream.read(&mut request).await.unwrap(), 0);
            stream.write_all(format!(
                "HTTP/1.1 307 Temporary Redirect\r\nLocation: http://{location}/v1\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            ).as_bytes()).await.unwrap();
        });
        let http = pooled_client_over(EgressPolicy::Development, 4);
        let response = http
            .get(format!("http://{first_addr}/v1"))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), reqwest::StatusCode::TEMPORARY_REDIRECT);
        server.await.unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(100), redirected.accept())
                .await
                .is_err()
        );
    }
}
