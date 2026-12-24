//! What a model or embedding provider's HTTP error status says about sending
//! the same request again (RFC 9110 §15.5 and §15.6).

/// Whether resending the same request can change a provider's refusal.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProviderRefusal {
    /// The provider may answer the same request differently later.
    Transient,
    /// The provider will refuse the same request again.
    Permanent,
}

impl ProviderRefusal {
    /// The class of a client-error (`4xx`) or server-error (`5xx`) status;
    /// `None` for any other status, which is not a refusal.
    ///
    /// A client error is permanent except `408 Request Timeout` (RFC 9110
    /// §15.5.9), `425 Too Early` (RFC 8470 §5.2) and `429 Too Many Requests`
    /// (RFC 6585 §4), each of which invites the same request later.
    ///
    /// A server error is transient except `501 Not Implemented` (RFC 9110
    /// §15.6.2: the server does not support the functionality the request
    /// requires) and `505 HTTP Version Not Supported` (§15.6.6: the server
    /// refuses the request's major protocol version), which describe the
    /// request rather than the server's state, so every resend meets them
    /// again (<https://www.rfc-editor.org/rfc/rfc9110#section-15.6>).
    #[must_use]
    pub const fn of(status: u16) -> Option<Self> {
        match status {
            408 | 425 | 429 => Some(Self::Transient),
            400..=499 | 501 | 505 => Some(Self::Permanent),
            500..=599 => Some(Self::Transient),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ProviderRefusal;

    #[test]
    fn a_status_that_describes_the_request_is_permanent_and_one_that_describes_the_server_is_not() {
        for status in [400, 401, 403, 404, 409, 413, 422, 499, 501, 505] {
            assert_eq!(
                ProviderRefusal::of(status),
                Some(ProviderRefusal::Permanent),
                "{status}"
            );
        }
        for status in [408, 425, 429, 500, 502, 503, 504, 529, 599] {
            assert_eq!(
                ProviderRefusal::of(status),
                Some(ProviderRefusal::Transient),
                "{status}"
            );
        }
        for status in [0, 100, 200, 204, 302, 399, 600] {
            assert_eq!(ProviderRefusal::of(status), None, "{status}");
        }
    }
}
