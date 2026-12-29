//! Phase-body envelopes transport their producers' bytes unchanged.

use brain_core::SpaceId;
use brain_storage::wal::kinds::WalRecordKind;
use brain_storage::wal::payload::PhaseBodyRecord;

const SPACE: [u8; 16] = [0x5C; 16];

/// **Scoped out: statement bodies.** A statement's object value is plaintext in
/// `rows.redb`, inside **I2**'s snapshot set, and §9a's own list records it as
/// not sealed. Sealing the WAL copy alone would be the cosmetic move §9a
/// refused when it required memory text and its analyzed term list to land
/// together: the row copy gives away what the log copy would hide, in the same
/// file and the same snapshot. The row store moves first or neither moves.
///
/// The mechanism this pins is that the phase-body envelope seals nothing: the
/// body reaches the log as the producer's own bytes, verbatim.
#[test]
fn a_phase_body_reaches_the_wal_verbatim_because_no_seal_sits_between() {
    const BODY: &[u8] = b"a statement object value, in the clear, as the row store holds it";
    let record = PhaseBodyRecord::new(
        WalRecordKind::StatementCreate,
        SpaceId::from(SPACE),
        BODY.to_vec(),
    );
    assert_eq!(
        record.body, BODY,
        "the envelope transports a phase body unchanged; sealing it is a change to the \
         producers and to the row store, not to this layer",
    );
}

/// **Scoped out: entity spellings.** Unlike a statement body, the row copy of a
/// spelling IS sealed, so the WAL copy is a real hole and closing it is not
/// cosmetic. It is scoped out for a different reason: replay does not copy a
/// spelling, it consumes one — it must OPEN the blob to re-seal the mention
/// under the mention row's own binding. That needs a key on the replay path
/// where the copy pattern needs none, and for an erased subject it changes what
/// a boot reconstructs from "a row without its bundle" to "an entity create
/// without its mention". A design decision, not a mechanical seal.
///
/// What this pins is the shape: the spelling is a plaintext `String` on the WAL
/// body, and the day that changes, the reason above has to be answered.
#[test]
fn a_mention_body_still_carries_its_spelling_as_plaintext() {
    const SPELLING: &str = "Priya";
    let body = brain_metadata::recovery::phase_bodies::MentionBody {
        spelling: SPELLING.to_string(),
        ..Default::default()
    };
    assert_eq!(
        body.spelling, SPELLING,
        "an entity spelling rides the phase body in the clear; sealing it needs a replay-side \
         key and a decision about what a boot reconstructs for an erased subject",
    );
}
