//! Conflict keys: the storage index entries one prepared derivation reads or
//! writes in an order-dependent way, so derivations of one space that share
//! none may commit in any order and reach the same state.
//!
//! A key is a 16-byte digest of its [`ConflictKind`] and the bytes of a stored
//! index key: a name tag, an entity id, a predicate's registry name. It is
//! never computed from words by a rule; the owner of the index derives it
//! from the same key the index stores. A result whose distinct keys exceed
//! its cap carries [`ConflictKeys::Space`], which conflicts with every other
//! result, so it is ordered strictly.

use crate::derivation_timing::{IdentityPath, IdentityPaths};

/// The index a conflict key names an entry of.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
#[repr(u8)]
pub enum ConflictKind {
    /// An entity type's identity tag of a spelling.
    Name,
    /// An entity type's alias tag of a spelling.
    Alias,
    /// An entity type's tag of one word of a name, as a part-of-name lookup
    /// compares words.
    Word,
    /// The kind an entity holds.
    Kind,
    /// The spellings an entity's rendered name is chosen from.
    MentionSet,
    /// A subject's name tag.
    SubjectName,
    /// The claims about one subject under one predicate.
    Cell,
    /// A space's predicate registered under one name.
    Vocab,
    /// A space's class registered under one name.
    Class,
    /// The edge of one relation between two entities.
    Edge,
    /// The one edge a to-one relation allows from or to an entity.
    Card,
    /// The reachability of a hierarchy relation.
    Hierarchy,
}

/// One storage index entry a derivation reads or writes.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct ConflictKey([u8; 16]);

impl ConflictKey {
    /// The key whose digest the index owner computed.
    #[must_use]
    pub const fn from_digest(digest: [u8; 16]) -> Self {
        Self(digest)
    }

    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.0
    }
}

/// The keys one prepared result reads and writes, or the whole space when
/// they exceed the result's cap.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ConflictKeys {
    /// The distinct keys read and written, each sorted.
    Keys {
        reads: Vec<ConflictKey>,
        writes: Vec<ConflictKey>,
    },
    /// Every key of the space: the result conflicts with every other one.
    Space,
}

impl ConflictKeys {
    /// Whether this result and `other` must commit in their origin order: one
    /// writes a key the other reads or writes, or either covers the space.
    #[must_use]
    pub fn conflicts_with(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Space, _) | (_, Self::Space) => true,
            (
                Self::Keys { reads, writes },
                Self::Keys {
                    reads: other_reads,
                    writes: other_writes,
                },
            ) => {
                shares(writes, other_reads)
                    || shares(writes, other_writes)
                    || shares(reads, other_writes)
            }
        }
    }

    /// Whether this result's preparation read a key `earlier` writes, or
    /// either covers the space: prepared before `earlier` applied, it read a
    /// state strict origin order never shows it. Writes alone to one key
    /// commute, since every key a result writes is a register its apply
    /// settles by origin.
    #[must_use]
    pub fn reads_writes_of(&self, earlier: &Self) -> bool {
        match (self, earlier) {
            (Self::Space, _) | (_, Self::Space) => true,
            (Self::Keys { reads, .. }, Self::Keys { writes, .. }) => shares(reads, writes),
        }
    }

    /// Whether either result read a key the other writes: neither may commit
    /// ahead of the other out of origin order.
    #[must_use]
    pub fn depends_either_way(&self, other: &Self) -> bool {
        self.reads_writes_of(other) || other.reads_writes_of(self)
    }

    /// The keys read; none for the whole space.
    #[must_use]
    pub fn reads(&self) -> &[ConflictKey] {
        match self {
            Self::Keys { reads, .. } => reads,
            Self::Space => &[],
        }
    }

    /// The keys written; none for the whole space.
    #[must_use]
    pub fn writes(&self) -> &[ConflictKey] {
        match self {
            Self::Keys { writes, .. } => writes,
            Self::Space => &[],
        }
    }

    #[must_use]
    pub fn is_space(&self) -> bool {
        matches!(self, Self::Space)
    }
}

/// Whether two sorted key lists hold a common key.
fn shares(left: &[ConflictKey], right: &[ConflictKey]) -> bool {
    let (mut left, mut right) = (left.iter().peekable(), right.iter().peekable());
    while let (Some(a), Some(b)) = (left.peek(), right.peek()) {
        match a.cmp(b) {
            std::cmp::Ordering::Less => {
                left.next();
            }
            std::cmp::Ordering::Greater => {
                right.next();
            }
            std::cmp::Ordering::Equal => return true,
        }
    }
    false
}

/// The keys of one result as they are gathered, holding at most `cap`
/// distinct keys; one more turns the set into the whole space and frees the
/// keys held.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ConflictKeySet {
    cap: usize,
    gathered: Option<(Vec<ConflictKey>, Vec<ConflictKey>)>,
}

impl ConflictKeySet {
    /// An empty set of at most `cap` distinct keys.
    #[must_use]
    pub fn new(cap: usize) -> Self {
        Self {
            cap,
            gathered: Some((Vec::new(), Vec::new())),
        }
    }

    /// Records that the result reads `key`.
    pub fn read(&mut self, key: ConflictKey) {
        self.add(key, false);
    }

    /// Records that the result writes `key`.
    pub fn write(&mut self, key: ConflictKey) {
        self.add(key, true);
    }

    /// Records every key `other` holds, or the whole space when it covers it.
    pub fn absorb(&mut self, other: &Self) {
        match &other.gathered {
            Some((reads, writes)) => {
                for &key in reads {
                    self.read(key);
                }
                for &key in writes {
                    self.write(key);
                }
            }
            None => self.gathered = None,
        }
    }

    fn add(&mut self, key: ConflictKey, write: bool) {
        let Some((reads, writes)) = &mut self.gathered else {
            return;
        };
        let list = if write { &mut *writes } else { &mut *reads };
        let Err(at) = list.binary_search(&key) else {
            return;
        };
        list.insert(at, key);
        if reads.len() + writes.len() > self.cap {
            self.gathered = None;
        }
    }

    /// The gathered keys.
    #[must_use]
    pub fn finish(self) -> ConflictKeys {
        match self.gathered {
            Some((reads, writes)) => ConflictKeys::Keys { reads, writes },
            None => ConflictKeys::Space,
        }
    }
}

/// What one preparation's entity resolution read and wrote that a memory
/// committed before it may change: each identity path other than the exact
/// name ([`IdentityPath`]) with the index entries it read, and the identity
/// entries it staged. A result whose trace is order-sensitive commits only
/// in its origin order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ResolutionTrace {
    paths: IdentityPaths,
    keys: ConflictKeySet,
}

impl ResolutionTrace {
    /// An empty trace holding at most `cap` distinct keys.
    #[must_use]
    pub fn new(cap: usize) -> Self {
        Self {
            paths: IdentityPaths::new(),
            keys: ConflictKeySet::new(cap),
        }
    }

    /// Records one resolution that took `path` and read `reads`.
    pub fn note(&mut self, path: IdentityPath, reads: impl IntoIterator<Item = ConflictKey>) {
        self.paths.note(path);
        for key in reads {
            self.keys.read(key);
        }
    }

    /// Records an index entry a resolution read that an earlier memory may
    /// change, where the resolution bound its entity by exact name or held
    /// kind: the result is not order-sensitive, but a result that writes the
    /// entry conflicts with it.
    pub fn read(&mut self, key: ConflictKey) {
        self.keys.read(key);
    }

    /// Records an index entry the resolution staged.
    pub fn write(&mut self, key: ConflictKey) {
        self.keys.write(key);
    }

    /// The identity paths taken, counted per resolution.
    #[must_use]
    pub const fn paths(&self) -> IdentityPaths {
        self.paths
    }

    /// Whether any resolution took a path other than the exact name, so the
    /// result waits until every memory before it committed.
    #[must_use]
    pub fn order_sensitive(&self) -> bool {
        self.paths.order_sensitive()
    }

    /// The keys read and staged.
    #[must_use]
    pub const fn keys(&self) -> &ConflictKeySet {
        &self.keys
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(byte: u8) -> ConflictKey {
        ConflictKey::from_digest([byte; 16])
    }

    fn keys(reads: &[u8], writes: &[u8]) -> ConflictKeys {
        let mut set = ConflictKeySet::new(8);
        reads.iter().for_each(|&byte| set.read(key(byte)));
        writes.iter().for_each(|&byte| set.write(key(byte)));
        set.finish()
    }

    #[test]
    fn a_later_result_depends_on_an_earlier_one_only_through_a_key_it_read() {
        let earlier = keys(&[1], &[2]);
        assert!(keys(&[2], &[]).reads_writes_of(&earlier));
        assert!(
            !keys(&[], &[2]).reads_writes_of(&earlier),
            "writes alone to one key commute"
        );
        assert!(
            !keys(&[], &[1]).reads_writes_of(&earlier),
            "a later write of a key the earlier result read leaves its preparation valid"
        );
        assert!(keys(&[], &[1]).depends_either_way(&earlier));
        assert!(ConflictKeys::Space.reads_writes_of(&keys(&[], &[])));
        assert!(keys(&[], &[]).reads_writes_of(&ConflictKeys::Space));
    }

    #[test]
    fn a_write_conflicts_with_a_read_or_write_of_the_same_key_and_reads_alone_do_not() {
        assert!(keys(&[], &[1]).conflicts_with(&keys(&[1], &[])));
        assert!(keys(&[1], &[]).conflicts_with(&keys(&[], &[1])));
        assert!(keys(&[], &[1]).conflicts_with(&keys(&[], &[1])));
        assert!(!keys(&[1], &[]).conflicts_with(&keys(&[1], &[])));
        assert!(!keys(&[1], &[2]).conflicts_with(&keys(&[3], &[4])));
    }

    #[test]
    fn keys_past_the_cap_cover_the_whole_space_and_conflict_with_every_result() {
        let mut set = ConflictKeySet::new(2);
        set.write(key(1));
        set.write(key(1));
        set.read(key(2));
        assert!(
            !set.clone().finish().is_space(),
            "a repeated key counts once"
        );
        set.read(key(3));
        let space = set.finish();
        assert!(space.is_space());
        assert!(space.conflicts_with(&keys(&[9], &[])));
        assert!(keys(&[], &[]).conflicts_with(&space));
    }

    #[test]
    fn a_trace_with_a_partial_name_miss_is_order_sensitive_and_keeps_its_reads() {
        let mut trace = ResolutionTrace::new(8);
        assert!(!trace.order_sensitive());
        trace.note(IdentityPath::PartialNameMiss, [key(4), key(5)]);
        assert!(trace.order_sensitive());
        assert_eq!(trace.paths().count(IdentityPath::PartialNameMiss), 1);
        assert_eq!(trace.keys().clone().finish().reads(), [key(4), key(5)]);
    }
}
