//! Idempotency cache helpers for the LLM extractor tier.
//!
//! Wraps the sealed, scoped cache in [`brain_metadata::LlmCacheDb`]. An entry
//! is keyed by the memory's `(namespace, space, subject, row)` and a keyed
//! digest of the request, with `(extractor_id, extractor_version, model_id)`
//! trailing, so two extractor versions can co-exist on the same memory and
//! the sweeper can drop entries by expiry. The value is sealed under the
//! memory's subject data key: erasing the subject destroys the key that opens
//! an entry and the key that addresses it.
//!
//! The namespace leads the key, so one tenant's paid completion is never
//! another's row. That is what the credential scope used to be part of the
//! key for, and it needs no component of its own here.

use std::sync::Arc;
use std::time::Duration;

use brain_metadata::{
    llm_cache_get, llm_cache_put, CacheRead, LlmCacheDb, LlmCacheKeying, LlmCacheRequest,
    SubjectDataKeys,
};
use parking_lot::Mutex;

pub(super) fn cache_get(
    cache: &Arc<Mutex<LlmCacheDb>>,
    keys: &dyn SubjectDataKeys,
    keying: &LlmCacheKeying,
    req: &LlmCacheRequest<'_>,
) -> CacheRead {
    let db = cache.lock();
    match db.read_txn() {
        Ok(rtxn) => llm_cache_get(&rtxn, Some(keys), keying, req),
        // An unreadable cache is a cold one: the caller re-derives.
        Err(_) => CacheRead::Miss,
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "mirrors llm_cache_put, whose parameters are the cache entry itself"
)]
pub(super) fn cache_put(
    cache: &Arc<Mutex<LlmCacheDb>>,
    keys: &dyn SubjectDataKeys,
    keying: &LlmCacheKeying,
    req: &LlmCacheRequest<'_>,
    response_blob: &[u8],
    token_count: u32,
    now_nanos: u64,
    ttl: Duration,
) -> Result<(), String> {
    let mut db = cache.lock();
    let wtxn = db
        .write_txn()
        .map_err(|e| format!("cache write_txn: {e}"))?;
    llm_cache_put(
        &wtxn,
        Some(keys),
        keying,
        req,
        response_blob,
        token_count,
        now_nanos,
        ttl,
    )
    .map_err(|e| format!("cache put: {e}"))?;
    wtxn.commit().map_err(|e| format!("cache commit: {e}"))?;
    Ok(())
}
