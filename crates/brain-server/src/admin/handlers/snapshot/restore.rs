//! `POST /v1/snapshots/{id}/restore?shard=N` — restore a shard from a
//! snapshot bundle.
//!
//! Restore is **destructive**: it replaces the shard's durable tree with the
//! complete bundle. On the next spawn, recovery replays the bundled WAL
//! above the checkpoint's durable LSN. The request
//! body must carry `{"confirm": true}`; anything else is a `400`.
//!
//! Brain restores by *placing files, then running normal recovery* — it
//! never hot-swaps a live shard's mmap or open redb file. The actual
//! file placement therefore requires the target shard to be **offline**.
//! This route always verifies the bundle (BLAKE3 of every file +
//! shard-UUID match) without touching the data dir; it performs the file
//! swap only when the shard is confirmed not serving. While the shard is
//! live it returns `409 Conflict` with the offline-restore instruction,
//! so the bundle is never swapped out from under a running mmap.

use std::path::PathBuf;
use std::sync::Arc;

use brain_http::body::ResponseBody;
use brain_storage::layout::SNAPSHOTS_DIR;
use bytes::Bytes;
use http::{Response, StatusCode};
use serde::Deserialize;
use tracing::{info, warn};

use crate::admin::query;
use crate::admin::util::{error_response, json_response};
use crate::admin::AdminState;
use crate::shard::restore::{restore_snapshot, verify_snapshot, RestoreError};

/// JSON body of the restore request.
#[derive(Debug, Deserialize)]
struct RestoreReq {
    /// Must be `true` — restore is destructive.
    #[serde(default)]
    confirm: bool,
}

pub async fn handle(
    id_str: &str,
    query_str: &str,
    body: Bytes,
    state: &Arc<AdminState>,
) -> Response<ResponseBody> {
    let Ok(snapshot_id) = id_str.parse::<u64>() else {
        return error_response(StatusCode::BAD_REQUEST, "snapshot id must be a u64\n");
    };
    let shard_id = match query::shard_required(query_str) {
        Ok(id) => id,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, &format!("{msg}\n")),
    };

    // Confirmation gate — destructive op.
    let req: RestoreReq = if body.is_empty() {
        RestoreReq { confirm: false }
    } else {
        match serde_json::from_slice(&body) {
            Ok(r) => r,
            Err(e) => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    &format!("invalid JSON body: {e}\n"),
                )
            }
        }
    };
    if !req.confirm {
        return error_response(
            StatusCode::BAD_REQUEST,
            "restore is destructive; send {\"confirm\":true} to proceed\n",
        );
    }

    let Some(shard) = state.shards.get(shard_id) else {
        return error_response(StatusCode::NOT_FOUND, "shard out of range\n");
    };

    // Derive the shard's data root + snapshot dir from the handle. The
    // shard root is the WAL directory's parent; snapshots live under
    // `<root>/snapshots/<id:020>`.
    let Some(shard_root) = shard.wal_dir().parent().map(PathBuf::from) else {
        return error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            "cannot derive shard root from wal dir\n",
        );
    };
    let snapshot_dir = shard_root
        .join(SNAPSHOTS_DIR)
        .join(format!("{snapshot_id:020}"));
    if !snapshot_dir.is_dir() {
        return error_response(
            StatusCode::NOT_FOUND,
            &format!("snapshot {snapshot_id} not found for shard {shard_id}\n"),
        );
    }
    let target_uuid = shard.shard_uuid();

    // Always verify first — never touch the data dir on a bad bundle.
    let snapshot_dir_v = snapshot_dir.clone();
    let verify =
        tokio::task::spawn_blocking(move || verify_snapshot(&snapshot_dir_v, target_uuid)).await;
    let manifest = match verify {
        Ok(Ok(m)) => m,
        Ok(Err(e)) => return restore_error_response(e),
        Err(join_err) => {
            warn!(error = %join_err, "restore verify task panicked");
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "restore verification task failed\n",
            );
        }
    };

    // Liveness guard: a live shard has its arena.mmap + redb file open.
    // Swapping the files underneath it would corrupt the running shard,
    // so we refuse while it's serving. `ping` round-trips through the
    // executor; if it succeeds the shard is live.
    if shard.ping().await.is_ok() {
        return json_response(
            StatusCode::CONFLICT,
            format!(
                "{{\"status\":\"verified\",\"snapshot_lsn\":{lsn},\"checkpoint_id\":{ckpt},\
                 \"detail\":\"shard {shard_id} is live; stop the shard process before restoring, \
                 then re-run restore — Brain places files then recovers on next spawn\"}}\n",
                lsn = manifest.snapshot_lsn,
                ckpt = manifest.checkpoint_id,
            ),
        );
    }

    // Shard is not serving — safe to place files. Recovery on the next
    // spawn replays the bundled WAL above snapshot_lsn and rebuilds HNSW.
    let res = tokio::task::spawn_blocking(move || {
        restore_snapshot(&snapshot_dir, &shard_root, target_uuid)
    })
    .await;
    match res {
        Ok(Ok(report)) => {
            info!(
                shard_id,
                snapshot_id,
                snapshot_lsn = report.snapshot_lsn,
                wal_segments = report.wal_segments_placed,
                "snapshot restored; re-spawn the shard to complete recovery"
            );
            json_response(
                StatusCode::OK,
                format!(
                    "{{\"status\":\"restored\",\"shard\":{shard_id},\"snapshot_lsn\":{lsn},\
                     \"checkpoint_id\":{ckpt},\"wal_segments_placed\":{segs}}}\n",
                    lsn = report.snapshot_lsn,
                    ckpt = report.checkpoint_id,
                    segs = report.wal_segments_placed,
                ),
            )
        }
        Ok(Err(e)) => restore_error_response(e),
        Err(join_err) => {
            warn!(error = %join_err, "restore task panicked");
            error_response(StatusCode::INTERNAL_SERVER_ERROR, "restore task failed\n")
        }
    }
}

fn restore_error_response(e: RestoreError) -> Response<ResponseBody> {
    // Map each variant to a status + client-safe message. The error's own
    // `Display` carries host internals (filesystem paths, redb detail), so
    // it is logged server-side but never echoed to the client.
    let (status, client_msg) = match &e {
        RestoreError::Manifest { .. } => (
            StatusCode::NOT_FOUND,
            "snapshot manifest missing or unreadable",
        ),
        RestoreError::ShardUuidMismatch { .. } => (
            StatusCode::UNPROCESSABLE_ENTITY,
            "snapshot does not belong to the target shard",
        ),
        RestoreError::Integrity { .. } | RestoreError::Incomplete { .. } => (
            StatusCode::UNPROCESSABLE_ENTITY,
            "snapshot failed integrity verification",
        ),
        RestoreError::Place { .. } => (
            StatusCode::INTERNAL_SERVER_ERROR,
            "restore failed while placing snapshot files",
        ),
    };
    warn!(error = %e, "snapshot restore failed");
    error_response(status, &format!("{client_msg}\n"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use http_body_util::BodyExt as _;

    async fn body_string(resp: Response<ResponseBody>) -> String {
        let bytes = resp
            .into_body()
            .collect()
            .await
            .expect("collect body")
            .to_bytes();
        String::from_utf8(bytes.to_vec()).expect("utf8")
    }

    #[tokio::test]
    async fn manifest_error_does_not_leak_filesystem_path() {
        // The Manifest variant carries an absolute PathBuf; its Display
        // would leak the host data-dir layout to the client.
        let secret_path = PathBuf::from("/srv/brain/data/shard-0/snapshots/000/manifest.json");
        let e = RestoreError::Manifest {
            path: secret_path.clone(),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "no such file"),
        };
        let resp = restore_error_response(e);
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
        let body = body_string(resp).await;
        assert!(
            !body.contains("/srv/brain/data"),
            "response leaked a filesystem path: {body}"
        );
        assert!(
            !body.contains("no such file"),
            "response leaked the io error detail: {body}"
        );
        assert!(
            body.contains("snapshot manifest"),
            "unexpected body: {body}"
        );
    }

    #[tokio::test]
    async fn place_error_does_not_leak_internal_detail() {
        let e = RestoreError::Place {
            file: "arena.bin".into(),
            source: std::io::Error::new(std::io::ErrorKind::PermissionDenied, "EACCES /root/x"),
        };
        let resp = restore_error_response(e);
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = body_string(resp).await;
        assert!(!body.contains("/root/x"), "leaked path: {body}");
        assert!(!body.contains("EACCES"), "leaked io detail: {body}");
    }
}
