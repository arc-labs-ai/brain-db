//! SPACE_CREATE / SPACE_LIST / SPACE_DELETE — space registry ops.
//!
//! Non-admin, scoped to the caller's `(namespace, space)`. CREATE and
//! DELETE act on the caller's effective space (selected by `act_as` or the
//! key's bound space); LIST enumerates the caller's namespace's spaces. The
//! CREATE and DELETE echo the human-readable effective space as `space`;
//! LIST carries one `SpaceView` per space, each with its own `space` string.

use crate::ops::memory::ActAs;

/// One space row in a [`SpaceListResponse`].
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SpaceView {
    /// The human-readable structured space string from the registry
    /// (e.g. `"support-bot:user123"`). The derived 16-byte storage id is
    /// what `space_id` means elsewhere; this is the string it comes from.
    pub space: String,
    pub created_at_unix_nanos: u64,
    pub last_active_unix_nanos: u64,
    pub memory_count: u64,
    pub session_count: u32,
}

// ============================================================
// SPACE_CREATE
// ============================================================

/// Extraction setting selected when provisioning a space.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExtractionMode {
    #[default]
    Enabled,
    Disabled,
}

impl ExtractionMode {
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        matches!(self, Self::Enabled)
    }
}

/// `SPACE_CREATE_REQ`. Provisions the caller's effective space explicitly;
/// idempotent (a create for an existing space returns the existing row).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SpaceCreateRequest {
    /// Opaque caller metadata blob (quota hints, labels). `None` for a bare
    /// provision.
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub metadata: Option<Vec<u8>>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
    #[serde(default, skip_serializing_if = "ExtractionMode::is_enabled")]
    pub extraction: ExtractionMode,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SpaceCreateResponse {
    /// The human-readable structured space string this create resolved
    /// to (as stored in the registry), not the derived storage id.
    pub space: String,
    /// `false` on an idempotent replay of an existing space.
    pub created: bool,
    pub created_at_unix_nanos: u64,
    pub last_active_unix_nanos: u64,
    pub memory_count: u64,
    pub session_count: u32,
}

// ============================================================
// SPACE_LIST
// ============================================================

/// `SPACE_LIST_REQ`. Lists the caller's namespace's spaces.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SpaceListRequest {
    /// Maximum entries to return. Zero and values above 1,000 use a limit of 1,000.
    pub limit: u32,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SpaceListResponse {
    pub spaces: Vec<SpaceView>,
    /// `true` when the listing covers every shard, exactly when the
    /// deployment has one shard: a space's rows are homed on one shard by
    /// `hash_space_to_shard`, and this handler sees only its own shard.
    /// `false` means the listing is partial and callers must treat it as such.
    pub cross_shard_complete: bool,
}

// ============================================================
// SPACE_DELETE
// ============================================================

/// `SPACE_DELETE_REQ`. GDPR erasure of the caller's effective space: removes
/// every row under `(namespace, space)`. Hard/immediate.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SpaceDeleteRequest {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub act_as: Option<ActAs>,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct SpaceDeleteResponse {
    /// The human-readable structured space string this delete targeted,
    /// not the derived storage id.
    pub space: String,
    /// `false` when the space had no registry row.
    pub existed: bool,
    /// Number of memories tombstoned by the cascade.
    pub memories_forgotten: u64,
}
