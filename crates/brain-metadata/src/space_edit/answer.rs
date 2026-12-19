//! What an edit answers, and its stored form in the edit's receipt.

use brain_core::truth::TrustTier;
use brain_core::{EntityId, MergeId, RelationId, StatementId, TombstoneReason};

use crate::statement::resolve::{tier_from_byte, tier_to_byte};

/// What a committed edit answers, and what its receipt answers to a repeat.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpaceEditAnswer {
    /// `new` replaced `old`; `version` is its place in the chain rooted at
    /// `chain_root`.
    Superseded {
        old: StatementId,
        new: StatementId,
        chain_root: StatementId,
        version: u32,
    },
    /// The claim was retired for `reason` and stays on record.
    Tombstoned {
        id: StatementId,
        reason: TombstoneReason,
    },
    /// The claim was withdrawn for reclamation.
    Retracted { id: StatementId },
    /// The claim was already withdrawn, for `reason`; nothing changed.
    AlreadyWithdrawn {
        id: StatementId,
        reason: TombstoneReason,
    },
    /// The claim was voided; `reverted_valid_to_count` restored claims got
    /// back the end it caused.
    Voided {
        id: StatementId,
        reverted_valid_to_count: u32,
    },
    /// The claim was already voided; nothing was restored again.
    AlreadyVoided { id: StatementId },
    /// The contest closed; `superseded_count` other claims were superseded by
    /// the survivor.
    ConflictResolved {
        survivor: StatementId,
        superseded_count: u32,
    },
    /// The claim moved from `previous_tier` to `new_tier`.
    Retiered {
        id: StatementId,
        previous_tier: TrustTier,
        new_tier: TrustTier,
    },
    /// The claim already sat at `tier`; nothing changed.
    AlreadyAtTier { id: StatementId, tier: TrustTier },
    /// `spellings` spellings were recorded as mentions of the entity.
    EntityUpdated { id: EntityId, spellings: u32 },
    /// The entity's identity moved to the new spelling.
    EntityRenamed { id: EntityId },
    /// `merged` now redirects to `survivor` under the audit `merge_id`;
    /// `proposals_removed` merge proposals naming `merged` were removed.
    EntityMerged {
        survivor: EntityId,
        merged: EntityId,
        merge_id: MergeId,
        statements_rerouted: u32,
        relations_rerouted: u32,
        proposals_removed: u32,
    },
    /// `restored` stands on its own again, apart from `survivor`.
    EntityUnmerged {
        restored: EntityId,
        survivor: EntityId,
    },
    /// The entity left resolution; `proposals_removed` merge proposals naming
    /// it were removed.
    EntityTombstoned {
        id: EntityId,
        proposals_removed: u32,
    },
    /// The entity was already tombstoned; nothing changed.
    EntityAlreadyTombstoned { id: EntityId },
    /// `new` replaced `old`; `version` is its place in the chain rooted at
    /// `chain_root`.
    RelationSuperseded {
        old: RelationId,
        new: RelationId,
        chain_root: RelationId,
        version: u32,
    },
    /// The relation was retired.
    RelationTombstoned { id: RelationId },
    /// The relation was already retired; nothing changed.
    RelationAlreadyTombstoned { id: RelationId },
}

const SUPERSEDED: u8 = 1;
const TOMBSTONED: u8 = 2;
const RETRACTED: u8 = 3;
const ALREADY_WITHDRAWN: u8 = 4;
const VOIDED: u8 = 5;
const ALREADY_VOIDED: u8 = 6;
const CONFLICT_RESOLVED: u8 = 7;
const RETIERED: u8 = 8;
const ALREADY_AT_TIER: u8 = 9;
const ENTITY_UPDATED: u8 = 10;
const ENTITY_RENAMED: u8 = 11;
const ENTITY_MERGED: u8 = 12;
const ENTITY_UNMERGED: u8 = 13;
const ENTITY_TOMBSTONED: u8 = 14;
const ENTITY_ALREADY_TOMBSTONED: u8 = 15;
const RELATION_SUPERSEDED: u8 = 16;
const RELATION_TOMBSTONED: u8 = 17;
const RELATION_ALREADY_TOMBSTONED: u8 = 18;

/// Appends the stored form of `answer` to `out`.
pub fn encode(answer: &SpaceEditAnswer, out: &mut Vec<u8>) {
    let id = |out: &mut Vec<u8>, id: &StatementId| out.extend_from_slice(&id.to_bytes());
    let raw = |out: &mut Vec<u8>, bytes: [u8; 16]| out.extend_from_slice(&bytes);
    let count = |out: &mut Vec<u8>, n: u32| out.extend_from_slice(&n.to_be_bytes());
    match answer {
        SpaceEditAnswer::Superseded {
            old,
            new,
            chain_root,
            version,
        } => {
            out.push(SUPERSEDED);
            id(out, old);
            id(out, new);
            id(out, chain_root);
            out.extend_from_slice(&version.to_be_bytes());
        }
        SpaceEditAnswer::Tombstoned { id: s, reason } => {
            out.push(TOMBSTONED);
            id(out, s);
            out.push(reason.as_u8());
        }
        SpaceEditAnswer::Retracted { id: s } => {
            out.push(RETRACTED);
            id(out, s);
        }
        SpaceEditAnswer::AlreadyWithdrawn { id: s, reason } => {
            out.push(ALREADY_WITHDRAWN);
            id(out, s);
            out.push(reason.as_u8());
        }
        SpaceEditAnswer::Voided {
            id: s,
            reverted_valid_to_count,
        } => {
            out.push(VOIDED);
            id(out, s);
            out.extend_from_slice(&reverted_valid_to_count.to_be_bytes());
        }
        SpaceEditAnswer::AlreadyVoided { id: s } => {
            out.push(ALREADY_VOIDED);
            id(out, s);
        }
        SpaceEditAnswer::ConflictResolved {
            survivor,
            superseded_count,
        } => {
            out.push(CONFLICT_RESOLVED);
            id(out, survivor);
            out.extend_from_slice(&superseded_count.to_be_bytes());
        }
        SpaceEditAnswer::Retiered {
            id: s,
            previous_tier,
            new_tier,
        } => {
            out.push(RETIERED);
            id(out, s);
            out.push(tier_to_byte(*previous_tier));
            out.push(tier_to_byte(*new_tier));
        }
        SpaceEditAnswer::AlreadyAtTier { id: s, tier } => {
            out.push(ALREADY_AT_TIER);
            id(out, s);
            out.push(tier_to_byte(*tier));
        }
        SpaceEditAnswer::EntityUpdated { id: e, spellings } => {
            out.push(ENTITY_UPDATED);
            raw(out, e.to_bytes());
            count(out, *spellings);
        }
        SpaceEditAnswer::EntityRenamed { id: e } => {
            out.push(ENTITY_RENAMED);
            raw(out, e.to_bytes());
        }
        SpaceEditAnswer::EntityMerged {
            survivor,
            merged,
            merge_id,
            statements_rerouted,
            relations_rerouted,
            proposals_removed,
        } => {
            out.push(ENTITY_MERGED);
            raw(out, survivor.to_bytes());
            raw(out, merged.to_bytes());
            raw(out, merge_id.to_bytes());
            count(out, *statements_rerouted);
            count(out, *relations_rerouted);
            count(out, *proposals_removed);
        }
        SpaceEditAnswer::EntityUnmerged { restored, survivor } => {
            out.push(ENTITY_UNMERGED);
            raw(out, restored.to_bytes());
            raw(out, survivor.to_bytes());
        }
        SpaceEditAnswer::EntityTombstoned {
            id: e,
            proposals_removed,
        } => {
            out.push(ENTITY_TOMBSTONED);
            raw(out, e.to_bytes());
            count(out, *proposals_removed);
        }
        SpaceEditAnswer::EntityAlreadyTombstoned { id: e } => {
            out.push(ENTITY_ALREADY_TOMBSTONED);
            raw(out, e.to_bytes());
        }
        SpaceEditAnswer::RelationSuperseded {
            old,
            new,
            chain_root,
            version,
        } => {
            out.push(RELATION_SUPERSEDED);
            raw(out, old.to_bytes());
            raw(out, new.to_bytes());
            raw(out, chain_root.to_bytes());
            count(out, *version);
        }
        SpaceEditAnswer::RelationTombstoned { id: r } => {
            out.push(RELATION_TOMBSTONED);
            raw(out, r.to_bytes());
        }
        SpaceEditAnswer::RelationAlreadyTombstoned { id: r } => {
            out.push(RELATION_ALREADY_TOMBSTONED);
            raw(out, r.to_bytes());
        }
    }
}

/// The answer `bytes` holds exactly, or `None` when they hold anything else.
pub fn decode(bytes: &[u8]) -> Option<SpaceEditAnswer> {
    let (&tag, body) = bytes.split_first()?;
    let mut reader = Reader(body);
    let answer = match tag {
        SUPERSEDED => SpaceEditAnswer::Superseded {
            old: reader.id()?,
            new: reader.id()?,
            chain_root: reader.id()?,
            version: reader.u32()?,
        },
        TOMBSTONED => SpaceEditAnswer::Tombstoned {
            id: reader.id()?,
            reason: TombstoneReason::from_u8(reader.u8()?)?,
        },
        RETRACTED => SpaceEditAnswer::Retracted { id: reader.id()? },
        ALREADY_WITHDRAWN => SpaceEditAnswer::AlreadyWithdrawn {
            id: reader.id()?,
            reason: TombstoneReason::from_u8(reader.u8()?)?,
        },
        VOIDED => SpaceEditAnswer::Voided {
            id: reader.id()?,
            reverted_valid_to_count: reader.u32()?,
        },
        ALREADY_VOIDED => SpaceEditAnswer::AlreadyVoided { id: reader.id()? },
        CONFLICT_RESOLVED => SpaceEditAnswer::ConflictResolved {
            survivor: reader.id()?,
            superseded_count: reader.u32()?,
        },
        RETIERED => SpaceEditAnswer::Retiered {
            id: reader.id()?,
            previous_tier: tier_from_byte(reader.u8()?)?,
            new_tier: tier_from_byte(reader.u8()?)?,
        },
        ALREADY_AT_TIER => SpaceEditAnswer::AlreadyAtTier {
            id: reader.id()?,
            tier: tier_from_byte(reader.u8()?)?,
        },
        ENTITY_UPDATED => SpaceEditAnswer::EntityUpdated {
            id: EntityId::from_bytes(reader.raw()?),
            spellings: reader.u32()?,
        },
        ENTITY_RENAMED => SpaceEditAnswer::EntityRenamed {
            id: EntityId::from_bytes(reader.raw()?),
        },
        ENTITY_MERGED => SpaceEditAnswer::EntityMerged {
            survivor: EntityId::from_bytes(reader.raw()?),
            merged: EntityId::from_bytes(reader.raw()?),
            merge_id: MergeId::from_bytes(reader.raw()?),
            statements_rerouted: reader.u32()?,
            relations_rerouted: reader.u32()?,
            proposals_removed: reader.u32()?,
        },
        ENTITY_UNMERGED => SpaceEditAnswer::EntityUnmerged {
            restored: EntityId::from_bytes(reader.raw()?),
            survivor: EntityId::from_bytes(reader.raw()?),
        },
        ENTITY_TOMBSTONED => SpaceEditAnswer::EntityTombstoned {
            id: EntityId::from_bytes(reader.raw()?),
            proposals_removed: reader.u32()?,
        },
        ENTITY_ALREADY_TOMBSTONED => SpaceEditAnswer::EntityAlreadyTombstoned {
            id: EntityId::from_bytes(reader.raw()?),
        },
        RELATION_SUPERSEDED => SpaceEditAnswer::RelationSuperseded {
            old: RelationId::from_bytes(reader.raw()?),
            new: RelationId::from_bytes(reader.raw()?),
            chain_root: RelationId::from_bytes(reader.raw()?),
            version: reader.u32()?,
        },
        RELATION_TOMBSTONED => SpaceEditAnswer::RelationTombstoned {
            id: RelationId::from_bytes(reader.raw()?),
        },
        RELATION_ALREADY_TOMBSTONED => SpaceEditAnswer::RelationAlreadyTombstoned {
            id: RelationId::from_bytes(reader.raw()?),
        },
        _ => return None,
    };
    reader.0.is_empty().then_some(answer)
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> Option<[u8; N]> {
        let (head, rest) = self.0.split_first_chunk::<N>()?;
        self.0 = rest;
        Some(*head)
    }

    fn u8(&mut self) -> Option<u8> {
        self.take::<1>().map(|[byte]| byte)
    }

    fn u32(&mut self) -> Option<u32> {
        self.take::<4>().map(u32::from_be_bytes)
    }

    /// A non-nil 16-byte id.
    fn raw(&mut self) -> Option<[u8; 16]> {
        self.take::<16>().filter(|bytes| *bytes != [0; 16])
    }

    fn id(&mut self) -> Option<StatementId> {
        self.raw().map(StatementId::from_bytes)
    }
}
