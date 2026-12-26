//! A live revocation denial is final for the connection: once a due recheck
//! finds the key revoked, or cannot read the key store, every later request
//! and push on that connection is refused without reading the store again.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

use super::*;

struct FixedKeyActivity {
    reads: AtomicUsize,
    answer: fn() -> Result<bool, brain_metadata::ApiKeyError>,
}

impl KeyActivity for FixedKeyActivity {
    fn resolve_handshake(self: Arc<Self>, _auth: &AuthPayload) -> Result<RequestScope, AuthError> {
        unreachable!("the revocation fixture starts with an established key")
    }

    fn is_key_active(&self, _key_hash: &[u8; 32]) -> Result<bool, brain_metadata::ApiKeyError> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        (self.answer)()
    }
}

async fn assert_denial_is_final(
    answer: fn() -> Result<bool, brain_metadata::ApiKeyError>,
    expected: fn(&LiveRevocationError) -> bool,
) {
    let store = Arc::new(FixedKeyActivity {
        reads: AtomicUsize::new(0),
        answer,
    });
    let gate = LiveRevocation::new([9; 32], store.clone());
    gate.set_last_check(
        Instant::now()
            .checked_sub(REVOCATION_RECHECK_WINDOW)
            .expect("elapsed recheck window"),
    );

    for attempt in 0..3 {
        let verdict = gate.enforce_live_revocation().await;
        assert!(
            verdict.as_ref().is_err_and(expected),
            "attempt {attempt}: {verdict:?}"
        );
    }
    assert_eq!(store.reads.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn a_revoked_key_stays_refused_inside_the_next_window() {
    assert_denial_is_final(
        || Ok(false),
        |error| matches!(error, LiveRevocationError::Revoked),
    )
    .await;
}

#[tokio::test]
async fn an_unreadable_key_store_stays_refused_inside_the_next_window() {
    assert_denial_is_final(
        || {
            Err(brain_metadata::ApiKeyError::Table(
                redb::TableError::TableDoesNotExist("api_keys".into()),
            ))
        },
        |error| matches!(error, LiveRevocationError::BackendUnavailable),
    )
    .await;
}
