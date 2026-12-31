//! An embeddings response built from a supplied wait asks for that wait, and a
//! zero wait asks for none, as a `retry-after-ms: 0` header does.

use std::time::Duration;

use brain_llm::embedding::transport::EmbedHttpResponse;

#[test]
fn a_zero_supplied_wait_requests_no_wait_and_any_other_is_kept_exactly() {
    for (supplied, expected) in [
        (0, None),
        (1, Some(Duration::from_millis(1))),
        (2_500, Some(Duration::from_millis(2_500))),
        (u64::MAX, Some(Duration::from_millis(u64::MAX))),
    ] {
        let response = EmbedHttpResponse::new(429, supplied, Vec::new());
        assert_eq!(response.signal().retry_after(), expected, "{supplied} ms");
        assert_eq!(response.signal().requests(), None);
        assert_eq!(response.signal().tokens(), None);
        assert!(!response.signal().stop_retrying());
    }
}
