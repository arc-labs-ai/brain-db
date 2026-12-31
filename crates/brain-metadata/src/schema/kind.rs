//! User-declared statement-kind registry ops.
//!
//! The six built-in kinds resolve via `brain_core::StatementKind::
//! builtin_behavior` and are never stored. This module interns
//! **user-declared** kinds (bytes `>= 6`) and resolves a stored byte back
//! to its [`KindBehavior`] on the read path. Mirrors the predicate-intern
//! pattern in [`super::predicate`].

use brain_core::{KindBehavior, KindCardinality, StatementKind, TemporalModel};
use redb::{ReadTransaction, ReadableTable, ReadableTableMetadata, WriteTransaction};

use crate::tables::id_cursor::{next_u8, KIND_BYTE_CURSOR_TABLE};
use crate::tables::kind::{KindDefinition, KINDS_BY_BYTE_TABLE, KINDS_TABLE};

#[derive(thiserror::Error, Debug)]
pub enum KindOpError {
    #[error("redb storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb table: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb commit: {0}")]
    Commit(#[from] redb::CommitError),
    #[error("kind registry full: no free Custom byte (cap 254)")]
    Capacity,
    #[error("kind {0:?} redeclared with conflicting behavior")]
    Conflict(String),
    /// Refuses allocating a custom kind byte in a store whose registry holds
    /// custom kinds but no byte mark: the mark is written with the first byte,
    /// so its absence there means it was lost, and allocating could reissue a
    /// byte that a statement still carries.
    #[error("the custom kind byte mark is missing from a store that has issued custom kind bytes")]
    IdMarkLost,
}

fn qname(namespace: &str, name: &str) -> String {
    format!("{namespace}:{name}")
}

/// Intern a user-declared kind, returning its `StatementKind::Custom`
/// discriminant. Idempotent: re-declaring with identical behavior returns
/// the existing byte; re-declaring with different behavior is a conflict
/// (matching the all-or-nothing schema-merge semantics).
#[allow(clippy::too_many_arguments)]
pub fn kind_intern(
    wtxn: &WriteTransaction,
    namespace: &str,
    name: &str,
    cardinality: KindCardinality,
    temporal: TemporalModel,
    polarity: bool,
    hint: &str,
    schema_version: u32,
    now_unix_nanos: u64,
) -> Result<StatementKind, KindOpError> {
    let q = qname(namespace, name);

    // Idempotency / conflict probe.
    let existing: Option<KindDefinition> = {
        let t = wtxn.open_table(KINDS_TABLE)?;
        let got = t.get(q.as_str())?.map(|g| g.value());
        got
    };
    if let Some(existing) = existing {
        let same = existing.cardinality == cardinality.as_u8()
            && existing.temporal == temporal.as_u8()
            && existing.polarity == polarity;
        if !same {
            return Err(KindOpError::Conflict(q));
        }
        return Ok(StatementKind::from_u8(existing.byte_id));
    }

    // Allocate the next free Custom byte (>= FIRST_CUSTOM_BYTE).
    let next_byte = kind_next_byte(wtxn)?;

    let row = KindDefinition {
        byte_id: next_byte,
        namespace: namespace.to_string(),
        name: name.to_string(),
        cardinality: cardinality.as_u8(),
        temporal: temporal.as_u8(),
        polarity,
        hint: hint.to_string(),
        schema_version,
        created_at_unix_nanos: now_unix_nanos,
    };
    {
        let mut t = wtxn.open_table(KINDS_TABLE)?;
        t.insert(q.as_str(), &row)?;
    }
    {
        let mut idx = wtxn.open_table(KINDS_BY_BYTE_TABLE)?;
        idx.insert(next_byte, q.as_str())?;
    }
    Ok(StatementKind::Custom(next_byte))
}

/// The next custom kind byte, advancing the store's byte mark.
///
/// A store with no mark has issued no custom kind byte, so numbering starts at
/// [`StatementKind::FIRST_CUSTOM_BYTE`]; one with no mark whose registry holds
/// a custom kind lost its mark and is refused.
fn kind_next_byte(wtxn: &WriteTransaction) -> Result<u8, KindOpError> {
    let next = next_u8(
        wtxn,
        KIND_BYTE_CURSOR_TABLE,
        |wtxn| -> Result<u8, KindOpError> {
            if wtxn.open_table(KINDS_BY_BYTE_TABLE)?.is_empty()?
                && wtxn.open_table(KINDS_TABLE)?.is_empty()?
            {
                Ok(StatementKind::FIRST_CUSTOM_BYTE - 1)
            } else {
                Err(KindOpError::IdMarkLost)
            }
        },
    )?;
    next.ok_or(KindOpError::Capacity)
}

/// Decode a stored [`KindDefinition`] row into a [`KindBehavior`].
fn behavior_of(row: &KindDefinition) -> KindBehavior {
    KindBehavior {
        cardinality: KindCardinality::from_u8(row.cardinality).unwrap_or(KindCardinality::Set),
        temporal: TemporalModel::from_u8(row.temporal).unwrap_or(TemporalModel::Atemporal),
        polarity: row.polarity,
    }
}

/// Resolve the behavior of any kind. Built-ins use the core const;
/// `Custom` bytes resolve via the registry. An unregistered Custom byte
/// degrades to Fact-like behavior (set / atemporal) rather than failing —
/// the read path never panics on a missing declaration.
pub fn kind_behavior(
    rtxn: &ReadTransaction,
    kind: StatementKind,
) -> Result<KindBehavior, KindOpError> {
    if let Some(b) = kind.builtin_behavior() {
        return Ok(b);
    }
    let StatementKind::Custom(byte) = kind else {
        // builtin_behavior covered every non-Custom variant.
        return Ok(KindBehavior::new(
            KindCardinality::Set,
            TemporalModel::Atemporal,
            false,
        ));
    };
    let qn: Option<String> = {
        let idx = rtxn.open_table(KINDS_BY_BYTE_TABLE)?;
        let hit = idx.get(byte)?;
        hit.map(|g| g.value().to_string())
    };
    let Some(qn) = qn else {
        return Ok(KindBehavior::new(
            KindCardinality::Set,
            TemporalModel::Atemporal,
            false,
        ));
    };
    let row: Option<KindDefinition> = {
        let t = rtxn.open_table(KINDS_TABLE)?;
        let hit = t.get(qn.as_str())?;
        hit.map(|g| g.value())
    };
    Ok(row.map(|r| behavior_of(&r)).unwrap_or_else(|| {
        KindBehavior::new(KindCardinality::Set, TemporalModel::Atemporal, false)
    }))
}

/// Whether a new `(subject, predicate)` assertion of this kind supersedes
/// the prior current value — i.e. the kind is single-valued and not an
/// event. Resolves built-ins via the core const and `Custom` via the
/// registry. Write-txn variant for the `statement_create` hot path.
pub fn kind_supersedes_w(
    wtxn: &WriteTransaction,
    kind: StatementKind,
) -> Result<bool, KindOpError> {
    if let Some(b) = kind.builtin_behavior() {
        return Ok(b.supersedes());
    }
    let StatementKind::Custom(byte) = kind else {
        return Ok(false);
    };
    let qn: Option<String> = {
        let idx = wtxn.open_table(KINDS_BY_BYTE_TABLE)?;
        let got = idx.get(byte)?.map(|g| g.value().to_string());
        got
    };
    let Some(qn) = qn else {
        return Ok(false);
    };
    let row: Option<KindDefinition> = {
        let t = wtxn.open_table(KINDS_TABLE)?;
        let got = t.get(qn.as_str())?.map(|g| g.value());
        got
    };
    Ok(row.map(|r| behavior_of(&r).supersedes()).unwrap_or(false))
}

/// All user-declared kinds, optionally restricted to one namespace, sorted by
/// qname for deterministic output.
pub fn kind_list(
    rtxn: &ReadTransaction,
    namespace_filter: Option<&str>,
) -> Result<Vec<KindDefinition>, KindOpError> {
    let t = rtxn.open_table(KINDS_TABLE)?;
    let mut out = Vec::new();
    for entry in t.iter()? {
        let (_, v) = entry?;
        let row = v.value();
        if let Some(namespace) = namespace_filter {
            if row.namespace != namespace {
                continue;
            }
        }
        out.push(row);
    }
    out.sort_by(|a, b| {
        (a.namespace.as_str(), a.name.as_str()).cmp(&(b.namespace.as_str(), b.name.as_str()))
    });
    Ok(out)
}

/// Render the active kind taxonomy for one tenant as a classifier-prompt
/// block. This block is substituted into an LLM prompt sent to a provider and
/// billed to one tenant's credentials, so it may contain only the six
/// deployment-wide built-ins and kinds that tenant declared; another tenant's
/// kind names and hint text are private schema and must never appear here.
/// The built-ins are unconditional so a tenant with no declarations still
/// receives a well-formed six-bullet taxonomy rather than an empty prompt.
pub fn render_declared_kinds_block(
    rtxn: &ReadTransaction,
    namespace: &str,
) -> Result<String, KindOpError> {
    let mut out = String::new();
    for (name, card, temporal, guide) in BUILTIN_KIND_GUIDE {
        out.push_str("- ");
        out.push_str(name);
        out.push_str(" (");
        out.push_str(card);
        out.push_str(", ");
        out.push_str(temporal);
        out.push_str("): ");
        out.push_str(guide);
        out.push('\n');
    }
    for k in kind_list(rtxn, Some(namespace))? {
        let card = if k.cardinality == KindCardinality::Single.as_u8() {
            "single"
        } else {
            "set"
        };
        let temporal = match TemporalModel::from_u8(k.temporal) {
            Some(TemporalModel::State) => "state",
            Some(TemporalModel::Event) => "event",
            _ => "atemporal",
        };
        out.push_str("- ");
        out.push_str(&k.namespace);
        out.push(':');
        out.push_str(&k.name);
        out.push_str(" (");
        out.push_str(card);
        out.push_str(", ");
        out.push_str(temporal);
        out.push(')');
        if !k.hint.is_empty() {
            out.push_str(": ");
            out.push_str(&k.hint);
        }
        out.push('\n');
    }
    Ok(out)
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::fresh_db;
    use redb::ReadableDatabase;

    const NOW: u64 = 1_700_000_000_000_000_000;

    #[test]
    fn intern_allocates_custom_byte_and_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();

        let k = kind_intern(
            &wtxn,
            "acme",
            "investment",
            KindCardinality::Set,
            TemporalModel::Event,
            false,
            "an entity funded another",
            1,
            NOW,
        )
        .unwrap();
        // First custom kind gets the first custom byte.
        assert_eq!(k, StatementKind::Custom(StatementKind::FIRST_CUSTOM_BYTE));

        // Re-declaring with identical behavior returns the same byte.
        let again = kind_intern(
            &wtxn,
            "acme",
            "investment",
            KindCardinality::Set,
            TemporalModel::Event,
            false,
            "an entity funded another",
            1,
            NOW,
        )
        .unwrap();
        assert_eq!(again, k);

        // A second distinct kind gets the next byte.
        let k2 = kind_intern(
            &wtxn,
            "acme",
            "sponsorship",
            KindCardinality::Single,
            TemporalModel::State,
            false,
            "",
            1,
            NOW,
        )
        .unwrap();
        assert_eq!(
            k2,
            StatementKind::Custom(StatementKind::FIRST_CUSTOM_BYTE + 1)
        );
    }

    #[test]
    fn intern_conflicts_on_divergent_redeclaration() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();
        kind_intern(
            &wtxn,
            "acme",
            "deal",
            KindCardinality::Set,
            TemporalModel::State,
            false,
            "",
            1,
            NOW,
        )
        .unwrap();
        let err = kind_intern(
            &wtxn,
            "acme",
            "deal",
            KindCardinality::Single,
            TemporalModel::State,
            false,
            "",
            1,
            NOW,
        );
        assert!(matches!(err, Err(KindOpError::Conflict(_))));
    }

    #[test]
    fn supersedes_is_kind_derived() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        let wtxn = db.begin_write().unwrap();

        // Built-ins: Attribute/Directive supersede; Relation/Event/Fact/Pref do not.
        assert!(kind_supersedes_w(&wtxn, StatementKind::Attribute).unwrap());
        assert!(kind_supersedes_w(&wtxn, StatementKind::Directive).unwrap());
        assert!(!kind_supersedes_w(&wtxn, StatementKind::Relation).unwrap());
        assert!(!kind_supersedes_w(&wtxn, StatementKind::Event).unwrap());
        assert!(!kind_supersedes_w(&wtxn, StatementKind::Fact).unwrap());
        assert!(!kind_supersedes_w(&wtxn, StatementKind::Preference).unwrap());

        // A custom single/state kind supersedes; a custom set kind does not.
        let single = kind_intern(
            &wtxn,
            "acme",
            "current_role",
            KindCardinality::Single,
            TemporalModel::State,
            false,
            "",
            1,
            NOW,
        )
        .unwrap();
        let set = kind_intern(
            &wtxn,
            "acme",
            "tag",
            KindCardinality::Set,
            TemporalModel::State,
            false,
            "",
            1,
            NOW,
        )
        .unwrap();
        assert!(kind_supersedes_w(&wtxn, single).unwrap());
        assert!(!kind_supersedes_w(&wtxn, set).unwrap());

        // An unregistered custom byte degrades to non-superseding.
        assert!(!kind_supersedes_w(&wtxn, StatementKind::Custom(200)).unwrap());
    }

    #[test]
    fn render_block_lists_builtins_then_custom() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        {
            let wtxn = db.begin_write().unwrap();
            kind_intern(
                &wtxn,
                "acme",
                "investment",
                KindCardinality::Set,
                TemporalModel::Event,
                false,
                "funded another",
                1,
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = db.begin_read().unwrap();
        let block = render_declared_kinds_block(&rtxn, "acme").unwrap();
        // All six built-ins plus the custom kind appear.
        for name in [
            "Attribute",
            "Relation",
            "Preference",
            "Event",
            "Directive",
            "Fact",
        ] {
            assert!(block.contains(name), "missing builtin {name}");
        }
        assert!(block.contains("acme:investment"));
        assert!(block.contains("funded another"));
    }

    #[test]
    fn render_block_contains_only_the_requested_namespace() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        {
            let wtxn = db.begin_write().unwrap();
            kind_intern(
                &wtxn,
                "acme",
                "investment",
                KindCardinality::Set,
                TemporalModel::Event,
                false,
                "funded another",
                1,
                NOW,
            )
            .unwrap();
            kind_intern(
                &wtxn,
                "globex",
                "sponsorship",
                KindCardinality::Set,
                TemporalModel::Event,
                false,
                "sponsored another",
                1,
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = db.begin_read().unwrap();
        let acme = render_declared_kinds_block(&rtxn, "acme").unwrap();
        let globex = render_declared_kinds_block(&rtxn, "globex").unwrap();
        assert!(acme.contains("acme:investment"));
        assert!(acme.contains("funded another"));
        assert!(!acme.contains("sponsorship"));
        assert!(!acme.contains("sponsored another"));
        assert!(globex.contains("globex:sponsorship"));
        assert!(globex.contains("sponsored another"));
        assert!(!globex.contains("investment"));
        assert!(!globex.contains("funded another"));
    }

    #[test]
    fn render_block_without_declarations_contains_only_builtins() {
        let dir = tempfile::tempdir().unwrap();
        let db = fresh_db(&dir);
        {
            let wtxn = db.begin_write().unwrap();
            kind_intern(
                &wtxn,
                "acme",
                "investment",
                KindCardinality::Set,
                TemporalModel::Event,
                false,
                "funded another",
                1,
                NOW,
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        let rtxn = db.begin_read().unwrap();
        let block = render_declared_kinds_block(&rtxn, "globex").unwrap();
        for name in [
            "Attribute",
            "Relation",
            "Preference",
            "Event",
            "Directive",
            "Fact",
        ] {
            assert!(block.contains(name), "missing builtin {name}");
        }
        assert!(!block.contains("acme"));
        assert_eq!(block.lines().count(), 6);
    }
}

/// One-line classifier guidance per built-in kind: (name, cardinality,
/// temporal, what-belongs-here).
const BUILTIN_KIND_GUIDE: [(&str, &str, &str, &str); 6] = [
    (
        "Attribute",
        "single",
        "state",
        "a single-valued current property of ONE entity (its city, role, age, name, status) — a new value replaces the old",
    ),
    (
        "Relation",
        "set",
        "state",
        "a link to ANOTHER entity (works_at, knows, married_to, has_child, located_in) — accumulates as a set",
    ),
    (
        "Preference",
        "set",
        "state",
        "the subject likes / wants / avoids something — carry the +/- polarity (a dislike is NOT a like)",
    ),
    (
        "Event",
        "set",
        "event",
        "something that HAPPENED at/over a time — an action, occurrence, or change (ran, moved, met, was born, graduated); takes event_at. Prefer Event over Fact for any action or occurrence",
    ),
    (
        "Directive",
        "single",
        "state",
        "a standing behavior rule for/about the subject (response style, standing instruction) — one rule per key",
    ),
    (
        "Fact",
        "set",
        "atemporal",
        "use ONLY when none of the above fits — the true fallback, not the default",
    ),
];
