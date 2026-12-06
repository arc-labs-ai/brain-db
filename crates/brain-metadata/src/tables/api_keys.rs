//! `api_keys` table — scope-bound credentials.
//!
//! Each row is keyed by `BLAKE3(secret) → ApiKeyRow`. The plaintext
//! secret never lives on disk; clients send the secret on the wire and
//! the server hashes it to look up the row.
//!
//! A secondary index `api_keys_by_space` lets admin ops list every key
//! issued to a given space without scanning the primary table.

use crate::impl_redb_rkyv_value;
use brain_core::SpaceId;
use redb::TableDefinition;

/// Primary table: `BLAKE3(secret_bytes)` → [`ApiKeyRow`].
pub const API_KEYS_TABLE: TableDefinition<'static, [u8; 32], ApiKeyRow> =
    TableDefinition::new("api_keys");

/// Secondary index: `(space_id, key_hash)` → `()`. Lets the admin
/// surface enumerate keys per space in O(log N) without scanning the
/// primary table.
pub const API_KEYS_BY_SPACE_TABLE: TableDefinition<'static, ([u8; 16], [u8; 32]), ()> =
    TableDefinition::new("api_keys_by_space");

/// Permission bitfield. The on-wire value is a `u32` so future
/// capabilities can land without a schema bump.
pub mod permissions {
    use brain_core::truth::TrustTier;

    /// May ENCODE memories.
    pub const ENCODE: u32 = 1 << 0;
    /// May RECALL / QUERY / PLAN / REASON.
    pub const RECALL: u32 = 1 << 1;
    /// May FORGET memories.
    pub const FORGET: u32 = 1 << 2;
    /// May LINK / UNLINK edges.
    pub const LINK: u32 = 1 << 3;
    /// May upload schemas.
    pub const SCHEMA_UPLOAD: u32 = 1 << 4;
    /// May mint and revoke API keys.
    pub const ADMIN: u32 = 1 << 5;
    /// May run data-plane ops on behalf of another identity via the
    /// per-request `act_as` field, bounded by the key's `may_act`
    /// allowlist. Held only by a trusted service principal (edge or
    /// gateway) — never a normal space key, and never part of a default
    /// bundle; it is always explicitly granted.
    pub const ACT_AS: u32 = 1 << 6;
    /// May register, inspect and remove the namespace's own LLM provider
    /// credential. Separate from [`ADMIN`] because a tenant who runs their
    /// own extraction budget needs it, and separate from the write bundle
    /// because handing it out with ordinary write access would let any key
    /// that can store a memory also replace the key that pays for
    /// processing it.
    pub const LLM_CREDENTIAL: u32 = 1 << 7;
    /// May run the four operations that move a claim's currency:
    /// `resolve_conflict`, `retract`, retroactive invalidation and
    /// `re-tier`.
    ///
    /// Insufficient on its own. Each of the four additionally requires the
    /// highest trust tier present in the contest, which
    /// [`may_move_currency`] decides — the bit says the identity may run
    /// the operation at all, the tier says which contests it may run it
    /// against. Never part of a bundle: excluding a claim removes it from
    /// every world-time read, so a key that can store a memory must not be
    /// able to make a higher-tier claim unreportable.
    pub const RESOLVE: u32 = 1 << 8;

    /// May read namespace configuration through the extractor list. Does
    /// not permit configuration changes or inspecting another tenant's
    /// configuration. Shared built-in extractors are included. Delegable:
    /// inspecting the granted namespace confers no authority beyond the
    /// delegator's scope.
    pub const INTROSPECT: u32 = 1 << 9;
    /// May replace and drop declared types in the caller's schema scope.
    /// Does not permit changes outside that scope or credential issuance.
    /// Replacements require explicit confirmation; drops must pass the
    /// type-reference checks. Delegable: schema changes stay within the
    /// scope the delegator granted.
    pub const SCHEMA_ADMIN: u32 = 1 << 10;
    /// May cancel a backfill in the caller's scope by its backfill id.
    /// Does not permit starting backfills or controlling another scope's
    /// runs. Delegable: cancellation controls only work in the scope the
    /// delegator granted and confers no additional authority.
    pub const MAINTENANCE: u32 = 1 << 11;

    /// Every capability bit this engine defines. A bitfield carrying
    /// anything outside this mask names a capability that does not exist.
    pub const ALL: u32 = ENCODE
        | RECALL
        | FORGET
        | LINK
        | SCHEMA_UPLOAD
        | ADMIN
        | ACT_AS
        | LLM_CREDENTIAL
        | RESOLVE
        | INTROSPECT
        | SCHEMA_ADMIN
        | MAINTENANCE;

    /// Common bundles. A standard space gets read + write + link.
    pub const STANDARD_SPACE: u32 = ENCODE | RECALL | FORGET | LINK;
    /// Read-only observer (no mutation).
    pub const READ_ONLY: u32 = RECALL | INTROSPECT;
    /// Ordinary reads, writes, additive schema uploads and configuration reads.
    pub const READ_WRITE: u32 = ENCODE | RECALL | FORGET | LINK | SCHEMA_UPLOAD | INTROSPECT;
    /// Full powers including admin.
    pub const FULL: u32 = ENCODE
        | RECALL
        | FORGET
        | LINK
        | SCHEMA_UPLOAD
        | ADMIN
        | LLM_CREDENTIAL
        | INTROSPECT
        | SCHEMA_ADMIN
        | MAINTENANCE;

    /// Bits that never survive a delegation hop: each one mints, grants or
    /// widens authority, and authority a delegated principal holds outlives
    /// the request it was delegated for.
    ///
    /// [`ADMIN`] mints and revokes keys, so a delegate holding it can issue
    /// itself a credential its delegator never authorized. [`ACT_AS`] is the
    /// right to delegate, so a delegate holding it re-delegates.
    /// [`LLM_CREDENTIAL`] replaces the credential the namespace pays with.
    pub const NON_DELEGABLE: u32 = ADMIN | ACT_AS | LLM_CREDENTIAL;

    /// Bits that may survive a delegation hop, subject to the delegator
    /// holding them and the delegation naming them.
    pub const DELEGABLE: u32 = ALL & !NON_DELEGABLE;

    /// Effective permissions of a delegated (`act_as`) identity:
    /// `grant & delegator & DELEGABLE`.
    ///
    /// Three bounds, all of them hard. The delegation must name a bit
    /// (`grant`); the delegator must hold it; and the bit must be
    /// delegable. Nothing is ORed in, so a delegated identity is never a
    /// superset of its delegator and a delegation that names nothing
    /// receives nothing — the read-only inspection a `FULL` operator needs
    /// is expressible, and so is the standard space set, by naming it.
    ///
    /// Re-delegation re-enters here with the delegated bits as `delegator`,
    /// so a bit lost at any hop stays lost for every hop after it.
    #[must_use]
    pub const fn delegated_permissions(delegator: u32, grant: u32) -> u32 {
        grant & delegator & DELEGABLE
    }

    /// Whether an identity may run one of the four operations that move a
    /// claim's currency — `resolve_conflict`, `retract`, retroactive
    /// invalidation and `re-tier`.
    ///
    /// Two conditions. The identity holds [`RESOLVE`], and its own tier is
    /// at least the highest tier present in the contest.
    ///
    /// The maximum over the contest is what the gate is taken against, not
    /// the survivor's tier and not the loser's: defeating a `Curated` claim
    /// requires `Curated`, whichever side of the contest that claim is on.
    /// A caller passes the tier computed from the acting credential, never
    /// one supplied by the request.
    #[must_use]
    pub fn may_move_currency(
        bits: u32,
        actor_tier: TrustTier,
        highest_in_contest: TrustTier,
    ) -> bool {
        bits & RESOLVE == RESOLVE && actor_tier >= highest_in_contest
    }
}

/// One row in [`API_KEYS_TABLE`]. The plaintext secret never lives
/// here; `key_hash` is the BLAKE3 of the secret bytes that the holder
/// presents on AUTH.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ApiKeyRow {
    /// BLAKE3 of the raw secret. Also the primary key — duplicated in
    /// the value so range scans don't need a join.
    pub key_hash: [u8; 32],
    /// Tenant identifier (organization-level scope).
    pub org_id: [u8; 16],
    /// Optional human/service identity. All-zero when the key is not
    /// bound to a specific user (machine credential).
    pub user_id: [u8; 16],
    /// Schema namespace this key is permitted to address (e.g.
    /// `"brain"` for the built-in noun set, `"acme"` for a tenant's
    /// custom schema). An empty string is no namespace lock, and
    /// dispatch refuses such a connection outright.
    pub namespace: String,
    /// The space identity this key acts as. Every operation issued
    /// while authenticated with this key is stamped with this space.
    pub space_id: [u8; 16],
    /// Structured human-readable selector that derives this exact
    /// `(namespace, space_id)`. Opaque-ID keys do not have one.
    space_name: Option<String>,
    /// Permission bitfield (see [`permissions`]).
    pub permissions: u32,
    /// Allowlist of namespaces this key may act *for* when it carries the
    /// [`permissions::ACT_AS`] bit and a request supplies an `act_as`
    /// target. Brain honors an `act_as` request only when the target
    /// namespace is in this set; a principal can never act as a namespace
    /// outside it. Empty for every non-`ACT_AS` key. A single `"*"` entry
    /// is the wildcard grant: the key may act as any namespace (the trusted
    /// gateway/edge front-door case, where the tenant set grows at runtime
    /// and can't be enumerated at mint time).
    pub may_act: Vec<String>,
    pub created_at_unix_nanos: u64,
    /// Watermark for the last recorded use of this key, moving forward
    /// only. No path records a use, so a key that has authenticated many
    /// times still reads zero; [`crate::api_keys::api_key_touch_last_used`]
    /// is the only writer and nothing calls it.
    pub last_used_at_unix_nanos: u64,
    /// Once flipped, the row stays in the table (for audit) but auth
    /// rejects on lookup.
    pub revoked: bool,
}

impl ApiKeyRow {
    #[must_use]
    pub fn new(
        key_hash: [u8; 32],
        org_id: [u8; 16],
        user_id: [u8; 16],
        namespace: String,
        space_id: [u8; 16],
        permissions: u32,
        created_at_unix_nanos: u64,
    ) -> Self {
        Self {
            key_hash,
            org_id,
            user_id,
            namespace,
            space_id,
            space_name: None,
            permissions,
            may_act: Vec::new(),
            created_at_unix_nanos,
            last_used_at_unix_nanos: 0,
            revoked: false,
        }
    }

    /// Attach a display name only when it derives the exact key-bound space.
    #[must_use]
    pub fn with_space_name(mut self, name: Option<String>) -> Self {
        self.space_name = name.filter(|name| {
            let derived: [u8; 16] = SpaceId::derive_from_string(&self.namespace, name).into();
            !name.is_empty() && derived == self.space_id
        });
        self
    }

    /// The structured display name bound to this key's exact namespace and space.
    #[must_use]
    pub fn space_name(&self) -> Option<&str> {
        self.space_name.as_deref()
    }

    /// True iff `op` is permitted under this key.
    #[must_use]
    pub fn allows(&self, op: u32) -> bool {
        self.permissions & op == op
    }
}

impl_redb_rkyv_value!(ApiKeyRow, "brain_metadata::ApiKeyRow::BoundSpaceName");

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::fresh_db;
    use redb::ReadableDatabase;
    use redb::ReadableTable;

    fn sample(byte: u8) -> ApiKeyRow {
        let mut hash = [0u8; 32];
        hash[31] = byte;
        let mut org = [0u8; 16];
        org[15] = byte;
        let mut user = [0u8; 16];
        user[14] = byte;
        let mut space = [0u8; 16];
        space[13] = byte;
        ApiKeyRow::new(
            hash,
            org,
            user,
            "acme".into(),
            space,
            permissions::STANDARD_SPACE,
            1_700_000_000_000_000_000,
        )
    }

    #[test]
    fn round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let row = sample(7);
        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(API_KEYS_TABLE).unwrap();
            t.insert(&row.key_hash, &row).unwrap();
        }
        wtxn.commit().unwrap();

        let rtxn = db.begin_read().unwrap();
        let t = rtxn.open_table(API_KEYS_TABLE).unwrap();
        assert_eq!(t.get(&row.key_hash).unwrap().unwrap().value(), row);
    }

    #[test]
    fn allows_checks_bitfield() {
        let mut row = sample(1);
        row.permissions = permissions::ENCODE | permissions::RECALL;
        assert!(row.allows(permissions::ENCODE));
        assert!(row.allows(permissions::RECALL));
        assert!(!row.allows(permissions::FORGET));
        assert!(!row.allows(permissions::ADMIN));
        // Compound: must have all requested bits.
        assert!(row.allows(permissions::ENCODE | permissions::RECALL));
        assert!(!row.allows(permissions::ENCODE | permissions::ADMIN));
    }

    #[test]
    fn mismatched_space_name_is_cleared() {
        let row = sample(9).with_space_name(Some("acme:worker".into()));
        assert_eq!(row.space_name(), None);

        let namespace = "acme".to_owned();
        let name = "acme:worker".to_owned();
        let space_id: [u8; 16] = SpaceId::derive_from_string(&namespace, &name).into();
        let row = ApiKeyRow::new(
            [9; 32],
            [1; 16],
            [2; 16],
            namespace,
            space_id,
            permissions::STANDARD_SPACE,
            1,
        )
        .with_space_name(Some(name.clone()));
        assert_eq!(row.space_name(), Some(name.as_str()));
    }

    #[test]
    fn row_encoding_names_the_bound_space_name_shape() {
        assert_eq!(
            <ApiKeyRow as redb::Value>::type_name(),
            redb::TypeName::new("brain_metadata::ApiKeyRow::BoundSpaceName")
        );
    }
}

#[cfg(test)]
mod permission_gate_tests {
    use super::permissions as bits;
    use brain_core::truth::TrustTier;

    /// A delegated identity never holds a bit its delegator lacks.
    #[test]
    fn a_delegation_cannot_exceed_its_delegator() {
        let delegator = bits::RECALL | bits::ACT_AS;
        assert_eq!(
            bits::delegated_permissions(delegator, bits::STANDARD_SPACE),
            bits::RECALL,
            "a read-only delegator must not hand out ENCODE, FORGET or LINK"
        );
    }

    /// A delegation that names nothing receives nothing: there is no floor.
    #[test]
    fn an_empty_grant_receives_nothing() {
        assert_eq!(bits::delegated_permissions(bits::FULL, 0), 0);
    }

    /// The standard space set is expressible by naming it.
    #[test]
    fn the_standard_space_set_delegates_intact() {
        assert_eq!(
            bits::delegated_permissions(bits::FULL | bits::ACT_AS, bits::STANDARD_SPACE),
            bits::STANDARD_SPACE
        );
    }

    /// Key issuance is bounded: a delegate cannot receive the bit that mints
    /// keys, so it cannot issue itself authority its delegator withheld.
    #[test]
    fn no_authority_bit_survives_delegation() {
        let everything = bits::FULL | bits::ACT_AS | bits::RESOLVE;
        let effective = bits::delegated_permissions(everything, everything);
        assert_eq!(effective & bits::ADMIN, 0, "ADMIN mints keys");
        assert_eq!(effective & bits::ACT_AS, 0, "ACT_AS re-delegates");
        assert_eq!(
            effective & bits::LLM_CREDENTIAL,
            0,
            "LLM_CREDENTIAL replaces the credential the namespace pays with"
        );
        assert_eq!(
            effective,
            bits::STANDARD_SPACE
                | bits::SCHEMA_UPLOAD
                | bits::RESOLVE
                | bits::INTROSPECT
                | bits::SCHEMA_ADMIN
                | bits::MAINTENANCE
        );
    }

    #[test]
    fn introspection_delegates_but_credential_authority_does_not() {
        assert_eq!(
            bits::delegated_permissions(bits::FULL, bits::INTROSPECT),
            bits::INTROSPECT
        );
        assert_eq!(bits::delegated_permissions(bits::FULL, bits::ADMIN), 0);
    }

    #[test]
    fn scoped_control_survives_delegation_without_authority_bits() {
        let scoped = bits::SCHEMA_ADMIN | bits::MAINTENANCE;
        let authority = bits::ADMIN | bits::ACT_AS | bits::LLM_CREDENTIAL;
        let grant = scoped | authority;
        let hop1 = bits::delegated_permissions(bits::ALL, grant);
        assert_eq!(hop1, scoped);
        assert_eq!(bits::delegated_permissions(hop1, grant), scoped);
        for bit in [bits::ADMIN, bits::ACT_AS, bits::LLM_CREDENTIAL] {
            assert_eq!(bits::delegated_permissions(bits::ALL, bit), 0);
        }
    }

    #[test]
    fn bundles_grant_only_their_intended_capabilities() {
        assert_eq!(
            bits::STANDARD_SPACE,
            bits::ENCODE | bits::RECALL | bits::FORGET | bits::LINK
        );
        assert_eq!(bits::READ_ONLY, bits::RECALL | bits::INTROSPECT);
        assert_eq!(bits::READ_WRITE & bits::INTROSPECT, bits::INTROSPECT);
        assert_eq!(
            bits::READ_WRITE & (bits::SCHEMA_ADMIN | bits::MAINTENANCE),
            0
        );
        let scoped = bits::INTROSPECT | bits::SCHEMA_ADMIN | bits::MAINTENANCE;
        assert_eq!(bits::FULL & scoped, scoped);
        assert_eq!(
            bits::NON_DELEGABLE,
            bits::ADMIN | bits::ACT_AS | bits::LLM_CREDENTIAL
        );
    }

    /// Delegation is a hard ceiling across hops.
    #[test]
    fn a_bit_lost_at_one_hop_is_lost_for_every_later_hop() {
        let root = bits::FULL | bits::ACT_AS | bits::RESOLVE;
        let hop1 = bits::delegated_permissions(root, bits::RECALL | bits::ENCODE);
        let hop2 = bits::delegated_permissions(hop1, root);
        assert_eq!(hop2, hop1);
        assert_eq!(hop2 & bits::SCHEMA_UPLOAD, 0);
    }

    /// The delegable and non-delegable masks partition every defined bit.
    #[test]
    fn every_bit_is_either_delegable_or_not() {
        assert_eq!(bits::DELEGABLE | bits::NON_DELEGABLE, bits::ALL);
        assert_eq!(bits::DELEGABLE & bits::NON_DELEGABLE, 0);
    }

    /// `RESOLVE` is in no bundle: a key that can store a memory cannot move
    /// a claim's currency.
    #[test]
    fn resolve_is_never_bundled() {
        for bundle in [
            bits::STANDARD_SPACE,
            bits::READ_ONLY,
            bits::READ_WRITE,
            bits::FULL,
        ] {
            assert_eq!(bundle & bits::RESOLVE, 0);
        }
    }

    /// The capability bit alone does not move a claim.
    #[test]
    fn the_tier_gate_binds_even_with_the_bit() {
        assert!(!bits::may_move_currency(
            bits::FULL | bits::RESOLVE,
            TrustTier::Observed,
            TrustTier::Curated
        ));
    }

    /// The gate is taken against the maximum tier in the contest, so an
    /// `ENCODE` key cannot resolve in favour of its own `Observed` claim
    /// against a `Curated` one.
    #[test]
    fn defeating_a_curated_claim_requires_curated() {
        assert!(!bits::may_move_currency(
            bits::RESOLVE,
            TrustTier::Asserted,
            TrustTier::Curated
        ));
        assert!(bits::may_move_currency(
            bits::RESOLVE,
            TrustTier::Curated,
            TrustTier::Curated
        ));
    }

    /// The tier alone does not move a claim either.
    #[test]
    fn the_capability_bit_binds_even_at_the_highest_tier() {
        assert!(!bits::may_move_currency(
            bits::FULL,
            TrustTier::Curated,
            TrustTier::Reported
        ));
    }
}
