//! Where a tenant's provider endpoint may be reached.
//!
//! Each namespace registers its own provider endpoint, so the host every
//! credential-bearing request is sent to is supplied by a tenant. This module
//! is the one place that decides whether an address may be connected to, and
//! every HTTP client in this crate is built over it.
//!
//! ## What this refuses
//!
//! - **Cloud metadata** (`169.254.169.254`), in every deployment. It is the
//!   one class an operator cannot widen: no inference endpoint serves there,
//!   and a request that reaches it returns the instance's own credentials.
//! - **Link-local, loopback, RFC1918, carrier-shared and unspecified
//!   addresses**, and their IPv6 counterparts — unique-local, link-local, and
//!   the deprecated IPv4-compatible block.
//! - **An mDNS name**, which names a host on the local segment.
//!
//! An IPv4 address written in IPv6 mapped form is reduced to its IPv4 value
//! first, so `::ffff:10.0.0.1` is refused as a private address rather than
//! treated as an unrecognised IPv6 one.
//!
//! ## When the decision is made
//!
//! On every connection, against the addresses the host actually resolved to —
//! not when a tenant registers the endpoint. A name checked at registration
//! can answer with a public address then and a private one later, and the
//! registered URL would still look public. A host written as a literal
//! address never resolves, so it is refused from the URL itself.
//!
//! ## What an operator may widen
//!
//! A deployment whose tenant endpoints genuinely sit on private addresses
//! names each range it permits. A permitted range outranks the refused
//! classes. The loopback answers to its own permission instead, so a
//! widened range can never make it reachable, and it is reachable by
//! default for a vLLM or Ollama on the same machine.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// The address a cloud instance's own credentials are served at; refused in
/// every deployment and the one class an operator cannot widen.
const CLOUD_METADATA: Ipv4Addr = Ipv4Addr::new(169, 254, 169, 254);
const MDNS_SUFFIX: &str = ".local";
const MDNS_NAME: &str = "local";

/// An IP address block used to widen the addresses a tenant endpoint may use.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cidr {
    addr: IpAddr,
    prefix_len: u8,
}

impl Cidr {
    const fn v4(a: u8, b: u8, c: u8, d: u8, prefix_len: u8) -> Self {
        Self {
            addr: IpAddr::V4(Ipv4Addr::new(a, b, c, d)),
            prefix_len,
        }
    }

    const fn v6(segments: [u16; 8], prefix_len: u8) -> Self {
        Self {
            addr: IpAddr::V6(Ipv6Addr::new(
                segments[0],
                segments[1],
                segments[2],
                segments[3],
                segments[4],
                segments[5],
                segments[6],
                segments[7],
            )),
            prefix_len,
        }
    }

    /// Parses a block and rejects host addresses written with a prefix.
    ///
    /// # Errors
    ///
    /// Returns an error when the text has no prefix, has an invalid address or
    /// prefix, names a prefix that is too long, or sets host bits.
    pub fn parse(text: &str) -> Result<Self, CidrError> {
        let Some((address, prefix)) = text.split_once('/') else {
            return Err(CidrError::NoPrefix(text.to_owned()));
        };
        let addr = address
            .parse::<IpAddr>()
            .map_err(|_| CidrError::BadAddress(address.to_owned()))?;
        let prefix_len = prefix
            .parse::<u8>()
            .map_err(|_| CidrError::BadPrefix(prefix.to_owned()))?;
        let max = match addr {
            IpAddr::V4(_) => 32,
            IpAddr::V6(_) => 128,
        };
        if prefix_len > max {
            return Err(CidrError::PrefixTooLong {
                prefix_len,
                family: match addr {
                    IpAddr::V4(_) => "IPv4",
                    IpAddr::V6(_) => "IPv6",
                },
            });
        }
        let block = Self { addr, prefix_len };
        if block.base() != addr {
            return Err(CidrError::NotABlock(text.to_owned()));
        }
        Ok(block)
    }

    /// The address with every bit below the prefix cleared.
    fn base(&self) -> IpAddr {
        match self.addr {
            IpAddr::V4(addr) => IpAddr::V4(Ipv4Addr::from(mask_u32(
                u32::from_be_bytes(addr.octets()),
                self.prefix_len,
            ))),
            IpAddr::V6(addr) => IpAddr::V6(Ipv6Addr::from(mask_u128(
                u128::from_be_bytes(addr.octets()),
                self.prefix_len,
            ))),
        }
    }

    /// Returns the number of address bits named by this block.
    #[must_use]
    pub const fn prefix_len(&self) -> u8 {
        self.prefix_len
    }

    /// Returns the base address of this block.
    #[must_use]
    pub const fn addr(&self) -> IpAddr {
        self.addr
    }

    /// Reports whether an address belongs to this block.
    #[must_use]
    pub fn contains(&self, addr: IpAddr) -> bool {
        match (self.addr, addr) {
            (IpAddr::V4(block), IpAddr::V4(addr)) => {
                let block = u32::from_be_bytes(block.octets());
                let addr = u32::from_be_bytes(addr.octets());
                mask_u32(block, self.prefix_len) == mask_u32(addr, self.prefix_len)
            }
            (IpAddr::V6(block), IpAddr::V6(addr)) => {
                let block = u128::from_be_bytes(block.octets());
                let addr = u128::from_be_bytes(addr.octets());
                mask_u128(block, self.prefix_len) == mask_u128(addr, self.prefix_len)
            }
            _ => false,
        }
    }
}

impl std::fmt::Display for Cidr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.addr, self.prefix_len)
    }
}

fn mask_u32(value: u32, prefix_len: u8) -> u32 {
    if prefix_len == 0 {
        0
    } else {
        value
            & u32::MAX
                .checked_shl(u32::from(32 - prefix_len))
                .unwrap_or(0)
    }
}

fn mask_u128(value: u128, prefix_len: u8) -> u128 {
    if prefix_len == 0 {
        0
    } else {
        value
            & u128::MAX
                .checked_shl(u32::from(128 - prefix_len))
                .unwrap_or(0)
    }
}

/// Errors returned while parsing an address block.
#[derive(thiserror::Error, Debug, Clone, PartialEq, Eq)]
pub enum CidrError {
    /// The range does not name a prefix length.
    #[error("missing '/<prefix>' in range '{0}'")]
    NoPrefix(String),
    /// The address portion is not an IP address.
    #[error("'{0}' is not an IP address")]
    BadAddress(String),
    /// The prefix portion is not a prefix length.
    #[error("'{0}' is not a prefix length")]
    BadPrefix(String),
    /// The prefix length exceeds the address family's size.
    #[error("prefix length {prefix_len} is too long for {family}")]
    PrefixTooLong {
        prefix_len: u8,
        family: &'static str,
    },
    /// The range names a host address instead of the block base.
    #[error("range '{0}' sets bits below its prefix; name the block, not a host in it")]
    NotABlock(String),
}

/// The address classes no tenant endpoint may be reached at. Loopback is
/// absent because it is governed by its own permission, and the IPv4-mapped
/// IPv6 block is absent because a mapped address is reduced to its IPv4 form
/// before any row is consulted.
const DENIED: &[(Cidr, &str)] = &[
    (Cidr::v4(0, 0, 0, 0, 8), "unspecified"),
    (Cidr::v4(10, 0, 0, 0, 8), "private"),
    (Cidr::v4(100, 64, 0, 0, 10), "shared address space"),
    (Cidr::v4(169, 254, 0, 0, 16), "link-local"),
    (Cidr::v4(172, 16, 0, 0, 12), "private"),
    (Cidr::v4(192, 168, 0, 0, 16), "private"),
    (
        Cidr::v6([0, 0, 0, 0, 0, 0, 0, 0], 96),
        "unspecified or IPv4-compatible",
    ),
    (Cidr::v6([0xfc00, 0, 0, 0, 0, 0, 0, 0], 7), "unique-local"),
    (Cidr::v6([0xfe80, 0, 0, 0, 0, 0, 0, 0], 10), "link-local"),
];

/// An IPv4 address written as an IPv6 one is the same address. A mapped form
/// is reduced to its IPv4 value before any rule is applied, so
/// `::ffff:10.0.0.1` is refused as a private address and `::ffff:169.254.169.254`
/// as cloud metadata.
fn canonical(addr: IpAddr) -> IpAddr {
    match addr {
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => IpAddr::V4(v4),
            None => IpAddr::V6(v6),
        },
        IpAddr::V4(v4) => IpAddr::V4(v4),
    }
}

/// Reasons an endpoint address or host is refused.
#[derive(thiserror::Error, Debug, Clone, PartialEq, Eq)]
pub enum EgressDenied {
    /// The host resolved to an address in a refused class.
    #[error("host '{host}' resolves to {addr}, which is {class}")]
    Address {
        host: String,
        addr: IpAddr,
        class: &'static str,
    },
    /// The host is named on the local network segment.
    #[error("host '{host}' is an mDNS name, which names a host on the local segment")]
    Mdns { host: String },
    /// No resolved address may be used for the endpoint.
    #[error("host '{host}' resolved to no address a tenant endpoint may be reached at")]
    NoPermittedAddress { host: String },
    /// The value is not an absolute URL with a host.
    #[error("'{0}' is not an absolute URL with a host")]
    Malformed(String),
}

/// The address permissions applied to a tenant provider endpoint.
#[derive(Clone, Debug)]
pub struct EgressPolicy {
    permitted: Vec<Cidr>,
    loopback: bool,
}

impl EgressPolicy {
    /// Creates an egress policy with operator-named ranges and loopback access.
    #[must_use]
    pub fn new(permitted: Vec<Cidr>, loopback: bool) -> Self {
        Self {
            permitted,
            loopback,
        }
    }

    /// Returns the operator-named ranges that may widen egress.
    #[must_use]
    pub fn permitted(&self) -> &[Cidr] {
        &self.permitted
    }

    /// Reports whether loopback is reachable.
    #[must_use]
    pub const fn loopback_permitted(&self) -> bool {
        self.loopback
    }

    /// Checks one address against the tenant egress policy.
    ///
    /// The loopback answers to its own permission and never to a widened
    /// range; cloud metadata is refused in every deployment and cannot be
    /// widened; an operator-named range outranks the refused classes; anything
    /// else reachable on the public internet is allowed.
    ///
    /// # Errors
    ///
    /// Returns the refused address class when the address may not be reached.
    pub fn check(&self, addr: IpAddr) -> Result<(), &'static str> {
        let addr = canonical(addr);
        if addr.is_loopback() {
            return if self.loopback {
                Ok(())
            } else {
                Err("loopback")
            };
        }
        if addr == IpAddr::V4(CLOUD_METADATA) {
            return Err("cloud metadata");
        }
        if self.permitted.iter().any(|block| block.contains(addr)) {
            return Ok(());
        }
        if let Some((_, class)) = DENIED.iter().find(|(block, _)| block.contains(addr)) {
            return Err(class);
        }
        Ok(())
    }

    /// Reports whether a host is an mDNS name, in either the bare or the
    /// fully-qualified form, ignoring ASCII case.
    #[must_use]
    pub fn is_mdns(host: &str) -> bool {
        let host = host.strip_suffix('.').unwrap_or(host);
        if host.eq_ignore_ascii_case(MDNS_NAME) {
            return true;
        }
        let bytes = host.as_bytes();
        bytes
            .len()
            .checked_sub(MDNS_SUFFIX.len())
            .is_some_and(|at| bytes[at..].eq_ignore_ascii_case(MDNS_SUFFIX.as_bytes()))
    }

    /// Checks a host literal or defers a name until its addresses are known.
    ///
    /// A name's addresses are judged when the connection is made; a name is
    /// not judged before it resolves.
    ///
    /// # Errors
    ///
    /// Returns an mDNS refusal or an address-class refusal for a literal host.
    pub fn check_host(&self, host: &str) -> Result<(), EgressDenied> {
        let host = host.strip_prefix('[').unwrap_or(host);
        let host = host.strip_suffix(']').unwrap_or(host);
        if Self::is_mdns(host) {
            return Err(EgressDenied::Mdns {
                host: host.to_owned(),
            });
        }
        let Ok(addr) = host.parse::<IpAddr>() else {
            return Ok(());
        };
        self.check(addr).map_or_else(
            |class| {
                Err(EgressDenied::Address {
                    host: host.to_owned(),
                    addr: canonical(addr),
                    class,
                })
            },
            |_| Ok(()),
        )
    }

    /// Checks the host carried by an absolute URL.
    ///
    /// # Errors
    ///
    /// Returns a malformed-URL refusal or the refusal returned for its host.
    pub fn check_url(&self, url: &str) -> Result<(), EgressDenied> {
        let parsed =
            reqwest::Url::parse(url).map_err(|_| EgressDenied::Malformed(url.to_owned()))?;
        let host = parsed
            .host_str()
            .ok_or_else(|| EgressDenied::Malformed(url.to_owned()))?;
        self.check_host(host)
    }

    /// Filters resolved addresses to those the policy allows.
    ///
    /// This judges a resolved address set and is applied on every connection
    /// rather than when an endpoint is registered, so a name that answers
    /// publicly once and privately later is still refused.
    ///
    /// # Errors
    ///
    /// Returns an error when no address in the set may be reached.
    pub fn filter_resolved(
        &self,
        host: &str,
        addrs: Vec<SocketAddr>,
    ) -> Result<Vec<SocketAddr>, EgressDenied> {
        let mut permitted = Vec::new();
        for sa in addrs {
            match self.check(sa.ip()) {
                Ok(()) => permitted.push(sa),
                Err(class) => tracing::warn!(
                    target: "brain_llm::egress",
                    host,
                    addr = %sa.ip(),
                    class,
                    "refused an address a tenant endpoint resolved to"
                ),
            }
        }
        if permitted.is_empty() {
            Err(EgressDenied::NoPermittedAddress {
                host: host.to_owned(),
            })
        } else {
            Ok(permitted)
        }
    }
}

impl Default for EgressPolicy {
    /// Nothing is widened, and the loopback is reachable so a vLLM or Ollama
    /// on the same machine serves a deployment that configured no range.
    fn default() -> Self {
        Self::new(Vec::new(), true)
    }
}

static POLICY: OnceLock<EgressPolicy> = OnceLock::new();

/// Set the egress policy. First call wins.
///
/// Must run during startup, before the first provider call. A later call is
/// ignored rather than panicking, and the returned flag lets a caller log the
/// fact.
pub fn configure(policy: EgressPolicy) -> bool {
    POLICY.set(policy).is_ok()
}

/// The live egress policy.
pub fn global() -> &'static EgressPolicy {
    POLICY.get_or_init(EgressPolicy::default)
}

/// How long a connection to a tenant's endpoint may take to establish.
///
/// An endpoint that accepts a connection and then never completes it holds a
/// socket open for as long as it chooses. Past this the attempt is abandoned.
pub const CONNECT_TIMEOUT: Duration = Duration::from_secs(5);

/// Resolves a host and keeps only the addresses the policy permits.
///
/// Resolution runs on every connection, so the address set is judged as it
/// stands when the credential is about to be sent. A name that answered with
/// a public address when a tenant registered it and answers with a private
/// one now is refused here, with the registered URL unchanged.
///
/// A host written as a literal address never reaches a resolver, so
/// [`EgressPolicy::check_url`] is what refuses one.
pub struct EgressResolver {
    policy: Arc<EgressPolicy>,
}

impl EgressResolver {
    /// A resolver over `policy`.
    #[must_use]
    pub fn new(policy: Arc<EgressPolicy>) -> Self {
        Self { policy }
    }
}

impl std::fmt::Debug for EgressResolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EgressResolver")
            .field("permitted", &self.policy.permitted().len())
            .field("loopback", &self.policy.loopback_permitted())
            .finish()
    }
}

/// Resolve `host` and return the addresses a connection may be made to.
///
/// # Errors
/// An mDNS refusal, the system resolver's own failure, or
/// [`EgressDenied::NoPermittedAddress`] when every address is refused.
async fn resolve_permitted(
    policy: Arc<EgressPolicy>,
    host: String,
) -> Result<reqwest::dns::Addrs, Box<dyn std::error::Error + Send + Sync>> {
    if EgressPolicy::is_mdns(&host) {
        return Err(Box::new(EgressDenied::Mdns { host }));
    }
    let resolved: Vec<SocketAddr> = tokio::net::lookup_host((host.as_str(), 0)).await?.collect();
    let permitted = policy.filter_resolved(&host, resolved)?;
    Ok(Box::new(permitted.into_iter()))
}

impl reqwest::dns::Resolve for EgressResolver {
    fn resolve(&self, name: reqwest::dns::Name) -> reqwest::dns::Resolving {
        Box::pin(resolve_permitted(
            Arc::clone(&self.policy),
            name.as_str().to_owned(),
        ))
    }
}

/// The HTTP client every credential-bearing request in this crate is sent on.
///
/// Carries the process-wide policy. See [`client_over`].
#[must_use]
pub fn client() -> reqwest::Client {
    client_over(Arc::new(global().clone()))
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
pub fn client_over(policy: Arc<EgressPolicy>) -> reqwest::Client {
    pooled_client_over(policy, usize::MAX)
}

/// The same client, keeping at most `idle_per_host` connections warm per host
/// between requests.
///
/// Every rule on [`client_over`] holds unchanged: the address is judged as the
/// connection is made, no proxy environment variable is read, and a redirect
/// is not followed. Only how many idle sockets the pool retains differs.
#[must_use]
pub fn pooled_client_over(policy: Arc<EgressPolicy>, idle_per_host: usize) -> reqwest::Client {
    reqwest::Client::builder()
        .dns_resolver(Arc::new(EgressResolver::new(policy)))
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .connect_timeout(CONNECT_TIMEOUT)
        .pool_max_idle_per_host(idle_per_host)
        .build()
        .expect("invariant: reqwest::Client::build is infallible with these settings")
}

/// The process-wide-policy client, keeping at most `idle_per_host` connections
/// warm per host.
#[must_use]
pub fn pooled_client(idle_per_host: usize) -> reqwest::Client {
    pooled_client_over(Arc::new(global().clone()), idle_per_host)
}

#[cfg(test)]
mod tests {
    use super::*;
    use reqwest::dns::Resolve;

    fn ip(text: &str) -> IpAddr {
        text.parse().expect("valid IP address")
    }

    #[test]
    fn cloud_metadata_is_refused() {
        let policy = EgressPolicy::new(Vec::new(), false);
        assert_eq!(policy.check(ip("169.254.169.254")), Err("cloud metadata"));
    }

    #[test]
    fn cloud_metadata_cannot_be_widened() {
        let policy = EgressPolicy::new(vec![Cidr::parse("169.254.0.0/16").unwrap()], false);
        assert_eq!(policy.check(ip("169.254.169.254")), Err("cloud metadata"));
        assert_eq!(policy.check(ip("169.254.1.1")), Ok(()));
    }

    #[test]
    fn link_local_is_refused() {
        assert_eq!(
            EgressPolicy::new(Vec::new(), false).check(ip("169.254.1.1")),
            Err("link-local")
        );
    }

    #[test]
    fn rfc1918_is_refused() {
        let policy = EgressPolicy::new(Vec::new(), false);
        assert_eq!(policy.check(ip("10.0.0.1")), Err("private"));
        assert_eq!(policy.check(ip("172.16.0.1")), Err("private"));
        assert_eq!(policy.check(ip("192.168.0.1")), Err("private"));
    }

    #[test]
    fn cgnat_is_refused() {
        assert_eq!(
            EgressPolicy::new(Vec::new(), false).check(ip("100.64.0.1")),
            Err("shared address space")
        );
    }

    #[test]
    fn unspecified_is_refused() {
        assert_eq!(
            EgressPolicy::new(Vec::new(), false).check(ip("0.0.0.0")),
            Err("unspecified")
        );
    }

    #[test]
    fn ipv6_unique_local_is_refused() {
        assert_eq!(
            EgressPolicy::new(Vec::new(), false).check(ip("fc00::1")),
            Err("unique-local")
        );
    }

    #[test]
    fn ipv6_link_local_is_refused() {
        assert_eq!(
            EgressPolicy::new(Vec::new(), false).check(ip("fe80::1")),
            Err("link-local")
        );
    }

    #[test]
    fn ipv6_unspecified_is_refused() {
        assert_eq!(
            EgressPolicy::new(Vec::new(), false).check(ip("::")),
            Err("unspecified or IPv4-compatible")
        );
    }

    #[test]
    fn ipv4_compatible_ipv6_is_refused() {
        assert_eq!(
            EgressPolicy::new(Vec::new(), false).check(ip("::0.0.0.2")),
            Err("unspecified or IPv4-compatible")
        );
    }

    #[test]
    fn an_ipv4_mapped_private_address_is_refused() {
        let policy = EgressPolicy::new(Vec::new(), false);
        assert_eq!(policy.check(ip("::ffff:10.0.0.1")), Err("private"));
        assert_eq!(
            policy.check(ip("::ffff:169.254.169.254")),
            Err("cloud metadata")
        );
        assert_eq!(policy.check(ip("::ffff:0:0")), Err("unspecified"));
        assert_eq!(policy.check(ip("::ffff:1.1.1.1")), Ok(()));
    }

    #[test]
    fn a_public_address_is_allowed() {
        let policy = EgressPolicy::new(Vec::new(), false);
        assert_eq!(policy.check(ip("1.1.1.1")), Ok(()));
        assert_eq!(policy.check(ip("2606:4700:4700::1111")), Ok(()));
    }

    /// Every refused block is pinned at both edges. A block checked only at
    /// its first address stays refused when its prefix is narrowed, and the
    /// addresses the narrowing exposes are the ones a deployment actually
    /// uses: `172.20.x`, `fd00::`, and the upper half of each private range.
    #[test]
    fn every_refused_block_is_refused_to_its_last_address() {
        let policy = EgressPolicy::new(Vec::new(), false);
        for (addr, class) in [
            ("0.255.255.255", "unspecified"),
            ("10.255.255.254", "private"),
            ("100.127.255.254", "shared address space"),
            ("169.254.255.254", "link-local"),
            ("172.20.0.1", "private"),
            ("172.31.255.254", "private"),
            ("192.168.255.254", "private"),
            ("::0.0.255.255", "unspecified or IPv4-compatible"),
            ("fd00::1", "unique-local"),
            ("fdff:ffff:ffff:ffff:ffff:ffff:ffff:ffff", "unique-local"),
            ("febf::1", "link-local"),
            ("fe80::ffff", "link-local"),
        ] {
            assert_eq!(policy.check(ip(addr)), Err(class), "{addr}");
        }
    }

    /// A URL with no host carries nothing to check, and a request to it sends
    /// a credential nowhere a rule has seen.
    #[test]
    fn a_url_without_a_host_is_refused() {
        let policy = EgressPolicy::new(Vec::new(), false);
        assert!(matches!(
            policy.check_url("file:///etc/passwd"),
            Err(EgressDenied::Malformed(_))
        ));
        assert!(matches!(
            policy.check_url("mailto:someone@example.com"),
            Err(EgressDenied::Malformed(_))
        ));
    }

    #[test]
    fn an_operator_widened_range_is_allowed_and_its_siblings_are_not() {
        let policy = EgressPolicy::new(vec![Cidr::parse("10.4.0.0/16").unwrap()], false);
        assert_eq!(policy.check(ip("10.4.1.1")), Ok(()));
        assert_eq!(policy.check(ip("10.5.1.1")), Err("private"));
        assert_eq!(policy.check(ip("192.168.1.1")), Err("private"));
    }

    #[test]
    fn loopback_is_allowed_only_under_the_development_exception() {
        let allowed = EgressPolicy::new(Vec::new(), true);
        assert_eq!(allowed.check(ip("127.0.0.1")), Ok(()));
        assert_eq!(allowed.check(ip("::1")), Ok(()));
        let denied = EgressPolicy::new(Vec::new(), false);
        assert_eq!(denied.check(ip("127.0.0.1")), Err("loopback"));
        assert_eq!(denied.check(ip("::1")), Err("loopback"));
        let widened = EgressPolicy::new(vec![Cidr::parse("127.0.0.0/8").unwrap()], false);
        assert_eq!(widened.check(ip("127.0.0.1")), Err("loopback"));
    }

    #[test]
    fn an_mdns_name_is_refused() {
        let policy = EgressPolicy::new(Vec::new(), false);
        assert!(matches!(
            policy.check_host("printer.local"),
            Err(EgressDenied::Mdns { .. })
        ));
        assert!(matches!(
            policy.check_host("LOCAL"),
            Err(EgressDenied::Mdns { .. })
        ));
        assert!(matches!(
            policy.check_host("printer.local."),
            Err(EgressDenied::Mdns { .. })
        ));
        assert_eq!(policy.check_host("aé.loca"), Ok(()));
        assert_eq!(policy.check_host("not-local.example.com"), Ok(()));
    }

    #[test]
    fn a_name_is_not_judged_before_it_resolves() {
        assert_eq!(
            EgressPolicy::new(Vec::new(), false).check_host("api.openai.com"),
            Ok(())
        );
    }

    #[test]
    fn a_literal_private_host_in_a_url_is_refused() {
        let policy = EgressPolicy::new(Vec::new(), false);
        assert!(matches!(
            policy.check_url("http://10.0.0.1:8000/v1"),
            Err(EgressDenied::Address { .. })
        ));
        assert!(matches!(
            policy.check_url("https://[::ffff:10.0.0.1]/v1"),
            Err(EgressDenied::Address { .. })
        ));
        assert_eq!(policy.check_url("https://api.openai.com/v1"), Ok(()));
        assert!(matches!(
            policy.check_url("not a url"),
            Err(EgressDenied::Malformed(_))
        ));
    }

    #[test]
    fn filter_resolved_keeps_only_permitted_addresses() {
        let policy = EgressPolicy::new(Vec::new(), false);
        let kept = policy
            .filter_resolved(
                "example.com",
                vec![
                    "10.0.0.1:443".parse().unwrap(),
                    "93.184.216.34:443".parse().unwrap(),
                ],
            )
            .unwrap();
        assert_eq!(kept, vec!["93.184.216.34:443".parse().unwrap()]);
        assert!(matches!(
            policy.filter_resolved("example.com", vec!["10.0.0.1:443".parse().unwrap()]),
            Err(EgressDenied::NoPermittedAddress { .. })
        ));
    }

    #[test]
    fn cidr_parse_refuses_a_host_bearing_range() {
        assert!(matches!(
            Cidr::parse("10.0.0.1/8"),
            Err(CidrError::NotABlock(_))
        ));
        assert!(Cidr::parse("10.0.0.0/8").is_ok());
        assert!(matches!(
            Cidr::parse("10.0.0.0"),
            Err(CidrError::NoPrefix(_))
        ));
        assert!(matches!(
            Cidr::parse("nope/8"),
            Err(CidrError::BadAddress(_))
        ));
        assert!(matches!(
            Cidr::parse("10.0.0.0/x"),
            Err(CidrError::BadPrefix(_))
        ));
        assert!(matches!(
            Cidr::parse("10.0.0.0/33"),
            Err(CidrError::PrefixTooLong { .. })
        ));
        assert!(matches!(
            Cidr::parse("::/129"),
            Err(CidrError::PrefixTooLong { .. })
        ));
    }

    #[test]
    fn a_zero_prefix_matches_its_whole_family() {
        assert!(Cidr::parse("0.0.0.0/0").unwrap().contains(ip("1.1.1.1")));
        assert!(!Cidr::parse("0.0.0.0/0").unwrap().contains(ip("::1")));
        assert!(Cidr::parse("::/0").unwrap().contains(ip("2606:4700::1")));
        assert!(!Cidr::parse("::/0").unwrap().contains(ip("1.1.1.1")));
    }

    /// `localhost` is an ordinary name whose refusal can only come from what
    /// it resolved to, which is what makes it the proof that the policy is
    /// applied at resolve time and not against the registered URL.
    #[tokio::test]
    async fn a_name_is_refused_for_what_it_resolves_to() {
        let strict = EgressResolver::new(Arc::new(EgressPolicy::new(Vec::new(), false)));
        let name = "localhost".parse().expect("a valid DNS name");
        let Err(refused) = strict.resolve(name).await else {
            panic!("a policy refusing the loopback must refuse every address localhost has");
        };
        assert!(
            refused
                .to_string()
                .contains("no address a tenant endpoint may be reached at"),
            "{refused}"
        );
    }

    #[tokio::test]
    async fn the_same_name_resolves_under_the_development_exception() {
        let permissive = EgressResolver::new(Arc::new(EgressPolicy::new(Vec::new(), true)));
        let name = "localhost".parse().expect("a valid DNS name");
        let addrs: Vec<SocketAddr> = permissive.resolve(name).await.expect("resolved").collect();
        assert!(!addrs.is_empty());
        assert!(addrs.iter().all(|a| a.ip().is_loopback()), "{addrs:?}");
    }

    #[tokio::test]
    async fn the_resolver_refuses_an_mdns_name_without_resolving_it() {
        let resolver = EgressResolver::new(Arc::new(EgressPolicy::default()));
        let name = "printer.local".parse().expect("a valid DNS name");
        let Err(refused) = resolver.resolve(name).await else {
            panic!("an mDNS name must be refused");
        };
        assert!(refused.to_string().contains("mDNS"), "{refused}");
    }

    /// A client built here reaches no proxy, proved against a control client
    /// that inherits the environment and does reach one.
    #[tokio::test]
    async fn proxy_environment_is_not_inherited() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("a loopback listener");
        let proxy = listener.local_addr().expect("the listener's address");
        std::env::remove_var("NO_PROXY");
        std::env::remove_var("no_proxy");
        std::env::set_var("HTTP_PROXY", format!("http://{proxy}"));

        let guarded = client_over(Arc::new(EgressPolicy::default()));
        let probe = tokio::spawn(async move {
            let _ = guarded.get("http://127.0.0.1:1/v1/models").send().await;
        });
        let unreached = tokio::time::timeout(Duration::from_millis(500), listener.accept()).await;
        probe.abort();
        assert!(unreached.is_err(), "the guarded client reached the proxy");

        let inheriting = reqwest::Client::builder().build().expect("built");
        let control = tokio::spawn(async move {
            let _ = inheriting.get("http://127.0.0.1:1/v1/models").send().await;
        });
        let reached = tokio::time::timeout(Duration::from_secs(5), listener.accept()).await;
        control.abort();
        std::env::remove_var("HTTP_PROXY");
        assert!(
            reached.is_ok(),
            "the control client did not reach the proxy, so this proves nothing"
        );
    }

    /// The refusal reaches the caller through the client, which is what proves
    /// the resolver is the one the client resolves with. A client built
    /// without it fails this request too, at the closed port, so only the
    /// refusal carried up the source chain tells the two apart.
    #[tokio::test]
    async fn a_client_refuses_a_name_that_resolves_to_a_refused_address() {
        let strict = client_over(Arc::new(EgressPolicy::new(Vec::new(), false)));
        let failed = strict
            .get("http://localhost:1/v1/models")
            .send()
            .await
            .expect_err("the loopback is refused by this policy");

        let mut reported = Vec::new();
        let mut source: Option<&(dyn std::error::Error + 'static)> = Some(&failed);
        while let Some(error) = source {
            reported.push(error.to_string());
            source = error.source();
        }
        assert!(
            reported
                .iter()
                .any(|m| m.contains("no address a tenant endpoint may be reached at")),
            "{reported:?}"
        );
    }

    /// The shared-pool client carries the same refusal as the one every
    /// credential-bearing request uses, so pooling a transport across tenants
    /// cannot widen where a tenant's key may be sent.
    #[tokio::test]
    async fn a_pooled_client_refuses_the_addresses_the_policy_refuses() {
        let strict = pooled_client_over(Arc::new(EgressPolicy::new(Vec::new(), false)), 4);
        let failed = strict
            .get("http://localhost:1/v1/models")
            .send()
            .await
            .expect_err("the loopback is refused by this policy");
        let mut reported = Vec::new();
        let mut source: Option<&(dyn std::error::Error + 'static)> = Some(&failed);
        while let Some(error) = source {
            reported.push(error.to_string());
            source = error.source();
        }
        assert!(
            reported
                .iter()
                .any(|m| m.contains("no address a tenant endpoint may be reached at")),
            "the refusal must reach the caller: {reported:?}"
        );
    }
}
