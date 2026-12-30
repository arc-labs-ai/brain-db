//! Late resolution: an open entity meets the identity it was waiting for.
//!
//! An open entity ([`EntityStanding::Open`]) holds the facts of a referring
//! role no identity resolved, and waits in [`crate::open_reference`] under
//! the keys its role carried. Identity arrives when a confirmed entity is
//! created, a spelling or description is bound to one, an open entity is
//! confirmed, or two entities merge. The writer then reads only the open
//! entities holding an arriving key, in the same write transaction as the
//! identity change:
//!
//! - an open entity whose key exactly one live confirmed entity holds is
//!   merged into it ([`LATE_RESOLUTION_REASON`]), its keys are retired and
//!   the space counts the reference resolved;
//! - an unscoped description no confirmed entity holds is held by the
//!   confirmed entities holding its words as a name: a name arriving settles
//!   the open entities described by its words as well;
//! - an open entity whose key several confirmed entities hold is proposed
//!   for review with each of them, and the space counts the ambiguity once,
//!   when its first proposal is parked;
//! - a key more open entities hold than one survivor absorbs
//!   ([`MAX_LATE_RESOLUTIONS_PER_KEY`]) merges none of them: those found are
//!   proposed for review with the key's holders;
//! - an open entity with a pending review proposal is merged by no
//!   automatic path, on arrival, on restore or after a merge: its key's
//!   holders are proposed for review alongside, and review decides.
//!
//! A key's holders are its live confirmed entities: none merged into
//! another, none tombstoned. They are counted without every confirmed entity
//! review judged distinct from the open entity, by an unmerge or a rejected
//! proposal ([`crate::entity::distinct`]), the verdict holding between the
//! two merge classes: a key whose only holder is such an entity, or one
//! merged with such an entity, leaves the open entity open, on arrival, on
//! restore and on every other path, so review's verdict is never undone
//! automatically.
//!
//! A merge refused by its bounds merges nothing and goes to review the same
//! way. An ambiguity is settled once: when review decides the open entity's
//! last pending proposal, or when the open entity is merged, confirmed or
//! discarded first.
//!
//! An open entity waits, and is counted open, only while an active memory
//! cites it. [`settle_open_support`] is the one decision every forget,
//! restore and unmerge applies to a live open entity:
//!
//! - an active memory cites it: it waits under its keys, and one that begins
//!   waiting again settles them against their current holders exactly as an
//!   arriving key does, so a key whose single holder arrived while it was
//!   forgotten resolves it on restore (an unmerge settles nothing: it is
//!   review's verdict that the entity is not its survivor);
//! - only a soft-forgotten memory cites it: it is discarded and keeps its
//!   pending proposals, so a restore counts it open again and, while a
//!   proposal is pending, ambiguous again and left to review: the restore
//!   merges it into no holder;
//! - nothing that can be restored cites it: it is discarded and its pending
//!   proposals are dismissed.
//!
//! An open entity resolved by any path, a late merge, a merge by hand or a
//! confirmation, has its pending proposals dismissed.
//!
//! The descriptions memories gave an open entity are kept as words and held
//! by nothing while it is open. When it is confirmed or merged into a
//! confirmed entity, each is held by the confirmed entity unless another
//! confirmed entity already holds it, and arrives in turn. Unmerging a late
//! merge returns those descriptions and restores the open entity.

use std::collections::BTreeSet;

use brain_core::{EntityId, MemoryId, MergeId};
use redb::{ReadableTable, WriteTransaction};

use super::{merge_rows, EntityMergeOpError, MergeActor, DEFAULT_MERGE_GRACE_NANOS};
use crate::entity::descriptions::{
    description_holder, descriptions_of, hold_description, release_description, words_tag,
    DescriptionHolder,
};
use crate::entity::distinct::judged_distinct;
use crate::entity::duplicates::{holders_of, park_reference_proposal, reference_proposal_id};
use crate::entity::key_words::{take_transferred, transfer_words, words_of};
use crate::entity::lifecycle::{citation_support, CitationSupport};
use crate::entity::ops::{entity_identity_get_inside_wtxn, EntityOpError};
use crate::entity::review::dismiss_pending_proposal;
use crate::entity::stated_aliases::{stated_holder_of_tag, StatedHolder};
use crate::entity::subject_names::{SUBJECT_NAMES_BY_ENTITY_TABLE, SUBJECT_NAMES_TABLE};
use crate::open_reference::{
    self, OpenReferenceKey, ReferenceKeyKind, Retired, MAX_LATE_RESOLUTIONS_PER_KEY,
};
use crate::space_settlement::{ResolutionEvent, SpaceSettlement};
use crate::space_stats::GraphRowTable;
use crate::tables::entity::{
    flags, EntityMetadata, EntityStanding, KeyWordsUse, OpenIdentity, ENTITIES_TABLE,
};
use crate::tables::scope::RowScope;
use crate::StatementWriteTransaction;

/// The reason a late merge records in its audit row.
pub const LATE_RESOLUTION_REASON: &str = "late resolution";

/// The confidence of a late merge: exactly one confirmed entity holds the
/// key the open entity waited under.
const LATE_MERGE_CONFIDENCE: f32 = 1.0;

/// What one settlement of arriving keys did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LateResolutions {
    /// Each open entity merged, with the confirmed entity it joined.
    pub merged: Vec<(EntityId, EntityId)>,
    /// Open entities proposed for review because several confirmed
    /// entities hold their key, the key was crowded, the merge was refused
    /// by its bounds, or review holds a pending proposal for them.
    pub reviewed: Vec<EntityId>,
    /// Open-reference rows the lookups read.
    pub rows_read: usize,
}

/// The confirmed entities a key names.
enum ConfirmedHolders {
    None,
    One(EntityId),
    Several(Vec<EntityId>),
    /// More rows hold the key than a lookup reads.
    Crowded,
}

/// The live confirmed entities a name key names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NameHolders {
    /// Each live confirmed entity holding the name, in ascending id order;
    /// empty when none does.
    Holders(Vec<EntityId>),
    /// More rows hold the name than a lookup reads.
    Crowded,
}

/// The live confirmed entities holding the name `key` in `scope`: as a
/// name, a confirmed alias, or the single holder of a stated alias. Never
/// writes.
///
/// # Errors
/// [`EntityOpError::MentionIndexCorrupt`] for a key that is not a name, or
/// the storage error redb reports.
pub fn confirmed_name_holders(
    wtxn: &WriteTransaction,
    scope: RowScope,
    key: OpenReferenceKey,
) -> Result<NameHolders, EntityOpError> {
    if key.kind() != ReferenceKeyKind::Name {
        return Err(EntityOpError::MentionIndexCorrupt);
    }
    Ok(match confirmed_holders(wtxn, scope, key)? {
        ConfirmedHolders::None => NameHolders::Holders(Vec::new()),
        ConfirmedHolders::One(holder) => NameHolders::Holders(vec![holder]),
        ConfirmedHolders::Several(holders) => NameHolders::Holders(holders),
        ConfirmedHolders::Crowded => NameHolders::Crowded,
    })
}

/// Registers the newly created open entity `entity` under `keys` and counts
/// the reference open when that registered a key: an entity holding no key
/// opens nothing that discarding it could close. `ambiguous_with` are the confirmed entities that
/// already held its key when it was created: each is proposed for review
/// with it, and the space counts the ambiguity when a proposal is parked.
///
/// # Errors
/// The storage or counting error the store reports; the caller aborts the
/// transaction.
pub fn open_entity(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    keys: &[OpenReferenceKey],
    ambiguous_with: &[EntityId],
    at_unix_nanos: u64,
) -> Result<(), EntityMergeOpError> {
    let registered =
        open_reference::register(wtxn, scope, entity, keys).map_err(EntityOpError::from)?;
    let mut events = Vec::new();
    if registered.opened {
        events.push(ResolutionEvent::ReferenceOpened);
    }
    if review(wtxn, scope, entity, ambiguous_with, at_unix_nanos)? {
        events.push(ResolutionEvent::AmbiguityRaised);
    }
    record(wtxn, &events)
}

/// Confirms the open entity `entity`, which typed evidence named: it stays
/// the same entity, its keys are retired, the space counts the reference
/// resolved, and every open entity waiting under a key it holds is settled.
/// A confirmed or absent entity changes nothing.
///
/// # Errors
/// As [`settle_arrivals`].
pub fn confirm_open_entity(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    entity: EntityId,
    at_unix_nanos: u64,
) -> Result<LateResolutions, EntityMergeOpError> {
    let Some(mut row) = entity_identity_get_inside_wtxn(wtxn, entity)? else {
        return Ok(LateResolutions::default());
    };
    if row.merged_into().is_some() || row.flags & flags::TOMBSTONED != 0 || !row.confirm() {
        return Ok(LateResolutions::default());
    }
    wtxn.open_table(ENTITIES_TABLE)?
        .put_graph_row(wtxn, &row.entity_id_bytes, &row)?;
    retire(wtxn, scope, entity, at_unix_nanos)?;
    hold_stated_descriptions(wtxn, scope, entity, entity)?;
    let arrivals = held_keys(wtxn, &row)?;
    settle_arrivals(wtxn, scope, &arrivals, at_unix_nanos)
}

/// Settles every open entity waiting under one of `arrivals`, keys a
/// confirmed entity of `scope` just came to hold. Keys a late merge hands
/// its survivor are settled in turn, in the same call.
///
/// # Errors
/// The storage, merge or counting error the store reports; the caller
/// aborts the transaction.
pub fn settle_arrivals(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    arrivals: &[OpenReferenceKey],
    at_unix_nanos: u64,
) -> Result<LateResolutions, EntityMergeOpError> {
    let mut outcome = LateResolutions::default();
    let mut seen = BTreeSet::new();
    let mut queue: Vec<OpenReferenceKey> = arrivals.to_vec();
    while let Some(key) = queue.pop() {
        if !seen.insert(key) {
            continue;
        }
        if key.kind() == ReferenceKeyKind::Name {
            // An unscoped description spelled as a name is that name's.
            queue.push(OpenReferenceKey::of_tag(
                ReferenceKeyKind::Description,
                key.tag(),
            ));
        }
        let matches = open_reference::matching(wtxn, scope, key, MAX_LATE_RESOLUTIONS_PER_KEY)
            .map_err(EntityOpError::from)?;
        outcome.rows_read += matches.rows_read();
        if matches.entities().is_empty() {
            continue;
        }
        let holders = referent_holders(wtxn, scope, key)?;
        for &open in matches.entities() {
            if !is_live_open(wtxn, scope, open)? {
                continue;
            }
            let candidates = match &holders {
                ConfirmedHolders::None | ConfirmedHolders::Crowded => continue,
                ConfirmedHolders::One(holder) => {
                    candidate_holders(wtxn, scope, open, std::slice::from_ref(holder))?
                }
                ConfirmedHolders::Several(holders) => {
                    candidate_holders(wtxn, scope, open, holders)?
                }
            };
            if candidates.is_empty() {
                continue;
            }
            // More open entities hold the key than one survivor absorbs, or
            // review holds a pending proposal for it: none is merged blind.
            let single = match candidates.as_slice() {
                [survivor] if !matches.more() && !awaits_review(wtxn, scope, open)? => {
                    Some(*survivor)
                }
                _ => None,
            };
            let Some(survivor) = single else {
                if review(wtxn, scope, open, &candidates, at_unix_nanos)? {
                    record(wtxn, &[ResolutionEvent::AmbiguityRaised])?;
                }
                outcome.reviewed.push(open);
                continue;
            };
            // The descriptions held by the open entity itself are carried to
            // the survivor by its merge redirect; only those it kept as
            // words are held anew.
            match merge_rows(
                wtxn,
                survivor,
                open,
                LATE_MERGE_CONFIDENCE,
                LATE_RESOLUTION_REASON.into(),
                MergeActor::System,
                DEFAULT_MERGE_GRACE_NANOS / 1_000_000_000,
                at_unix_nanos,
            ) {
                Ok(_) => {}
                Err(EntityMergeOpError::BoundExceeded(_)) => {
                    if review(wtxn, scope, open, &[survivor], at_unix_nanos)? {
                        record(wtxn, &[ResolutionEvent::AmbiguityRaised])?;
                    }
                    outcome.reviewed.push(open);
                    continue;
                }
                Err(error) => return Err(error),
            }
            retire(wtxn, scope, open, at_unix_nanos)?;
            queue.extend(hold_stated_descriptions(wtxn, scope, open, survivor)?);
            outcome.merged.push((open, survivor));
        }
    }
    Ok(outcome)
}

/// The open-reference bookkeeping of a merge of `merged` into `survivor`:
/// an open `merged` is resolved, and the open entities waiting under the
/// keys `merged` hands a confirmed survivor are settled.
pub fn after_merge(
    wtxn: &StatementWriteTransaction,
    survivor: EntityId,
    merged: EntityId,
    at_unix_nanos: u64,
) -> Result<(), EntityMergeOpError> {
    let merged_row = entity_identity_get_inside_wtxn(wtxn, merged)?
        .ok_or(EntityMergeOpError::EntityNotFound(merged))?;
    let scope = merged_row.scope();
    if merged_row.standing() == EntityStanding::Open {
        retire(wtxn, scope, merged, at_unix_nanos)?;
    }
    let survivor_confirmed = entity_identity_get_inside_wtxn(wtxn, survivor)?
        .is_some_and(|row| row.standing() == EntityStanding::Confirmed);
    if !survivor_confirmed {
        return Ok(());
    }
    // A confirmed merged entity hands its keys to the survivor; an open one
    // was resolved by this merge and hands only the descriptions it kept.
    let arrivals = match merged_row.standing() {
        EntityStanding::Confirmed => held_keys(wtxn, &merged_row)?,
        EntityStanding::Open => hold_stated_descriptions(wtxn, scope, merged, survivor)?,
    };
    settle_arrivals(wtxn, scope, &arrivals, at_unix_nanos)?;
    Ok(())
}

/// The open-reference bookkeeping of an unmerge restoring `merged` from
/// `survivor` at `at_unix_nanos`: the descriptions `merged` handed
/// `survivor` are returned, and an open `merged` takes the standing its
/// citations support ([`settle_open_support`]). The unmerge is review's
/// verdict that it is not `survivor`, so the keys it waits under again are
/// not settled against their holders.
pub fn after_unmerge(
    wtxn: &WriteTransaction,
    survivor: EntityId,
    merged: &EntityMetadata,
    at_unix_nanos: u64,
) -> Result<(), EntityMergeOpError> {
    let scope = merged.scope();
    for tag in take_transferred(
        wtxn,
        scope,
        survivor,
        merged.entity_id(),
        KeyWordsUse::DescriptionKey,
    )? {
        release_description(wtxn, scope, survivor, tag)?;
    }
    apply_open_support(wtxn, merged, None, at_unix_nanos)?;
    Ok(())
}

/// Gives the live open entity of `row` the standing its citations support
/// at `at_unix_nanos`, `departing` being the memory a hard FORGET removes in
/// this transaction:
///
/// - an active memory cites it: it waits under the keys it holds, and keys
///   it begins waiting under again are settled against their current
///   holders as [`settle_arrivals`] settles an arriving key;
/// - only memories a restore can bring back cite it: it stops waiting and
///   keeps its pending review proposals for the restore;
/// - nothing that can be restored cites it: it stops waiting and its
///   pending review proposals are dismissed.
///
/// A confirmed, merged or tombstoned entity changes nothing.
///
/// # Errors
/// The storage, merge or counting error the store reports; the caller
/// aborts the transaction.
pub fn settle_open_support(
    wtxn: &StatementWriteTransaction,
    row: &EntityMetadata,
    departing: Option<MemoryId>,
    at_unix_nanos: u64,
) -> Result<LateResolutions, EntityMergeOpError> {
    let keys = apply_open_support(wtxn, row, departing, at_unix_nanos)?;
    settle_arrivals(wtxn, row.scope(), &keys, at_unix_nanos)
}

/// The standing decision of [`settle_open_support`], without settling keys.
/// Returns the keys the entity began waiting under again.
fn apply_open_support(
    wtxn: &WriteTransaction,
    row: &EntityMetadata,
    departing: Option<MemoryId>,
    at_unix_nanos: u64,
) -> Result<Vec<OpenReferenceKey>, EntityMergeOpError> {
    let (scope, entity) = (row.scope(), row.entity_id());
    if !is_live_open(wtxn, scope, entity)? {
        return Ok(Vec::new());
    }
    match citation_support(wtxn, scope, entity, departing)? {
        CitationSupport::Active => wait_again(wtxn, row),
        CitationSupport::Restorable => {
            discard(wtxn, scope, entity, Discard::Restorable, at_unix_nanos)?;
            Ok(Vec::new())
        }
        CitationSupport::Unsupported => {
            discard(wtxn, scope, entity, Discard::Final, at_unix_nanos)?;
            Ok(Vec::new())
        }
    }
}

/// Registers the live open entity of `row` again under the keys it holds.
/// When that registered a key the space counts the reference open, and
/// ambiguous when a review proposal kept across its discard is pending.
/// Returns the keys it began waiting under; none when it waited already or
/// holds no key.
fn wait_again(
    wtxn: &WriteTransaction,
    row: &EntityMetadata,
) -> Result<Vec<OpenReferenceKey>, EntityMergeOpError> {
    let (scope, entity) = (row.scope(), row.entity_id());
    let keys = held_keys(wtxn, row)?;
    let registered =
        open_reference::register(wtxn, scope, entity, &keys).map_err(EntityOpError::from)?;
    if !registered.opened {
        return Ok(Vec::new());
    }
    let mut events = vec![ResolutionEvent::ReferenceOpened];
    if open_reference::awaits_review(wtxn, scope, entity).map_err(EntityOpError::from)? {
        events.push(ResolutionEvent::AmbiguityRaised);
    }
    record(wtxn, &events)?;
    Ok(keys)
}

/// Whether a discarded open entity can be restored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Discard {
    /// A restore can bring back a memory citing it: its pending review
    /// proposals are kept.
    Restorable,
    /// Nothing can bring it back: its pending review proposals are
    /// dismissed.
    Final,
}

/// Discards the open entity `entity`, which no active memory cites: its
/// keys are retired, a pending ambiguity is settled and the space counts
/// the reference discarded. An entity holding no key was resolved or
/// discarded already and counts nothing.
fn discard(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    discard: Discard,
    at_unix_nanos: u64,
) -> Result<(), EntityMergeOpError> {
    let ambiguous = match discard {
        Discard::Restorable => {
            open_reference::awaits_review(wtxn, scope, entity).map_err(EntityOpError::from)?
        }
        Discard::Final => dismiss_proposals(wtxn, scope, entity, at_unix_nanos)?,
    };
    match open_reference::retire(wtxn, scope, entity).map_err(EntityOpError::from)? {
        Retired::Keys(_) => {
            let mut events = vec![ResolutionEvent::ReferenceDiscarded];
            if ambiguous {
                events.push(ResolutionEvent::AmbiguitySettled);
            }
            record(wtxn, &events)
        }
        Retired::NotRegistered => Ok(()),
    }
}

/// Dismisses every pending review proposal the open entity `entity`
/// awaits, at `at_unix_nanos`: it can no longer wait for one. Returns
/// whether it awaited review.
fn dismiss_proposals(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    at_unix_nanos: u64,
) -> Result<bool, EntityMergeOpError> {
    let candidates =
        open_reference::stop_awaiting_review(wtxn, scope, entity).map_err(EntityOpError::from)?;
    for &candidate in &candidates {
        let proposal = MergeId::from_bytes(reference_proposal_id(entity, candidate));
        dismiss_pending_proposal(wtxn, scope, proposal, at_unix_nanos)?;
    }
    Ok(!candidates.is_empty())
}

/// Holds by the confirmed entity `onto` each description the entity `from`
/// keeps as words but does not hold, unless another confirmed entity holds
/// it already: a description identifies one entity at most. `from` is the
/// open entity confirmed (`onto == from`) or merged into `onto`; the words
/// of a merged entity are copied to `onto` for an unmerge to return.
/// Returns the description keys `onto` came to hold.
fn hold_stated_descriptions(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    from: EntityId,
    onto: EntityId,
) -> Result<Vec<OpenReferenceKey>, EntityOpError> {
    let held: BTreeSet<_> = descriptions_of(wtxn, scope, from)?
        .into_iter()
        .map(|key| key.tag())
        .collect();
    let mut arrived = Vec::new();
    for (tag, row) in words_of(wtxn, scope, from, KeyWordsUse::DescriptionKey)? {
        if held.contains(&tag) {
            continue;
        }
        match description_holder(wtxn, scope, tag)? {
            DescriptionHolder::Absent => {}
            DescriptionHolder::One(holder) if holder == onto => {}
            DescriptionHolder::One(_)
            | DescriptionHolder::Several(_)
            | DescriptionHolder::Crowded => continue,
        }
        let Some(words) = words_tag(wtxn, scope, tag, &row)? else {
            continue;
        };
        let key = OpenReferenceKey::of_tag(ReferenceKeyKind::Description, tag);
        if hold_description(wtxn, scope, onto, key, words)? {
            if from != onto {
                transfer_words(wtxn, scope, from, onto, KeyWordsUse::DescriptionKey, tag)?;
            }
            arrived.push(key);
        }
    }
    Ok(arrived)
}

/// The keys the entity of `row` itself holds. An open named entity waits
/// under its name, whose type-free tag is its identity tag; an open
/// described entity under its descriptions. A confirmed entity holds its
/// indexed spellings as name keys and its descriptions as description keys.
fn held_keys(
    wtxn: &WriteTransaction,
    row: &EntityMetadata,
) -> Result<Vec<OpenReferenceKey>, EntityOpError> {
    let (scope, entity) = (row.scope(), row.entity_id());
    match row.open_identity() {
        Some(OpenIdentity::Named) => Ok(vec![OpenReferenceKey::of_tag(
            ReferenceKeyKind::Name,
            row.name_tag,
        )]),
        Some(OpenIdentity::Described) => descriptions_of(wtxn, scope, entity),
        None => {
            let mut keys = Vec::new();
            let (ns, space, id) = (scope.namespace_id, scope.space_id_bytes, entity.to_bytes());
            let names = wtxn.open_table(SUBJECT_NAMES_BY_ENTITY_TABLE)?;
            for entry in names.range((ns, space, id, [0; 32])..=(ns, space, id, [0xFF; 32]))? {
                let (key, _) = entry?;
                keys.push(OpenReferenceKey::of_tag(
                    ReferenceKeyKind::Name,
                    key.value().3,
                ));
            }
            drop(names);
            keys.extend(descriptions_of(wtxn, scope, entity)?);
            Ok(keys)
        }
    }
}

/// The live confirmed entities holding `key`: for a name, its holders as a
/// name or confirmed alias and its single-holder stated holder; for a
/// description, its holders.
fn confirmed_holders(
    wtxn: &WriteTransaction,
    scope: RowScope,
    key: OpenReferenceKey,
) -> Result<ConfirmedHolders, EntityOpError> {
    let mut holders = BTreeSet::new();
    match key.kind() {
        ReferenceKeyKind::Name => {
            let Some(named) = holders_of(wtxn, SUBJECT_NAMES_TABLE, scope, key.tag())? else {
                return Ok(ConfirmedHolders::Crowded);
            };
            holders.extend(named);
            match stated_holder_of_tag(wtxn, scope, key.tag())? {
                StatedHolder::One(id) => {
                    holders.insert(id);
                }
                StatedHolder::Absent | StatedHolder::Several => {}
            }
        }
        ReferenceKeyKind::Description => match description_holder(wtxn, scope, key.tag())? {
            DescriptionHolder::Absent => {}
            DescriptionHolder::One(id) => {
                holders.insert(id);
            }
            DescriptionHolder::Several(several) => holders.extend(several),
            DescriptionHolder::Crowded => return Ok(ConfirmedHolders::Crowded),
        },
    }
    let mut confirmed = Vec::with_capacity(holders.len());
    for id in holders {
        if entity_identity_get_inside_wtxn(wtxn, id)?.is_some_and(|row| {
            row.standing() == EntityStanding::Confirmed
                && row.merged_into().is_none()
                && row.flags & flags::TOMBSTONED == 0
        }) {
            confirmed.push(id);
        }
    }
    Ok(match confirmed.as_slice() {
        [] => ConfirmedHolders::None,
        [only] => ConfirmedHolders::One(*only),
        _ => ConfirmedHolders::Several(confirmed),
    })
}

/// The live confirmed entities an open entity waiting under `key` refers
/// to: a name's holders; a description's holders, else, when none holds it,
/// the holders of the name its words spell under the same tag. A scoped
/// description's tag is no name's, so only an unscoped description is ever
/// resolved by name.
fn referent_holders(
    wtxn: &WriteTransaction,
    scope: RowScope,
    key: OpenReferenceKey,
) -> Result<ConfirmedHolders, EntityOpError> {
    match confirmed_holders(wtxn, scope, key)? {
        ConfirmedHolders::None if key.kind() == ReferenceKeyKind::Description => confirmed_holders(
            wtxn,
            scope,
            OpenReferenceKey::of_tag(ReferenceKeyKind::Name, key.tag()),
        ),
        holders => Ok(holders),
    }
}

/// The entities of `holders` that `entity` may be merged into, or proposed
/// for review with, by any automatic path: every holder whose merge class
/// review has not judged distinct from `entity`'s
/// ([`crate::entity::distinct::judged_distinct`]), in the order given. The
/// one eligibility decision of late resolution and of every review-proposal
/// producer; an empty answer leaves `entity` as it is.
///
/// # Errors
/// The storage error redb reports.
pub fn candidate_holders(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    holders: &[EntityId],
) -> Result<Vec<EntityId>, EntityOpError> {
    let mut candidates = Vec::with_capacity(holders.len());
    for &holder in holders {
        if !judged_distinct(wtxn, scope, entity, holder)? {
            candidates.push(holder);
        }
    }
    Ok(candidates)
}

/// Whether review holds a pending proposal for the open entity `entity`.
fn awaits_review(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
) -> Result<bool, EntityOpError> {
    Ok(open_reference::awaits_review(wtxn, scope, entity)?)
}

/// Whether `entity` is a live, unmerged open entity of `scope`.
fn is_live_open(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
) -> Result<bool, EntityOpError> {
    Ok(
        entity_identity_get_inside_wtxn(wtxn, entity)?.is_some_and(|row| {
            row.scope() == scope
                && row.flags & flags::TOMBSTONED == 0
                && row.merged_into().is_none()
                && row.standing() == EntityStanding::Open
        }),
    )
}

/// Retires the keys of the open entity `entity` and dismisses its pending
/// review proposals at `at_unix_nanos`: it was resolved. A waiting entity
/// counts the reference resolved and settles a pending ambiguity; a
/// discarded one was counted neither open nor ambiguous and counts nothing.
fn retire(
    wtxn: &WriteTransaction,
    scope: RowScope,
    entity: EntityId,
    at_unix_nanos: u64,
) -> Result<(), EntityMergeOpError> {
    let retired = open_reference::retire(wtxn, scope, entity).map_err(EntityOpError::from)?;
    let ambiguous = dismiss_proposals(wtxn, scope, entity, at_unix_nanos)?;
    match retired {
        Retired::Keys(_) => {
            let mut events = vec![ResolutionEvent::ReferenceResolved];
            if ambiguous {
                events.push(ResolutionEvent::AmbiguitySettled);
            }
            record(wtxn, &events)
        }
        Retired::NotRegistered => Ok(()),
    }
}

/// Proposes `open` for review with each of `holders`. Returns whether
/// `open` became ambiguous: a proposal was newly parked while none of its
/// proposals was pending.
fn review(
    wtxn: &WriteTransaction,
    scope: RowScope,
    open: EntityId,
    holders: &[EntityId],
    at_unix_nanos: u64,
) -> Result<bool, EntityOpError> {
    let mut became = false;
    for &holder in holders {
        if holder != open && park_reference_proposal(wtxn, scope, open, holder, at_unix_nanos)? {
            became |= open_reference::await_review(wtxn, scope, open, holder)?;
        }
    }
    Ok(became)
}

fn record(wtxn: &WriteTransaction, events: &[ResolutionEvent]) -> Result<(), EntityMergeOpError> {
    SpaceSettlement::record_resolution(wtxn, events).map_err(EntityOpError::from)?;
    Ok(())
}
