//! A refile under a new analyzer keeps every memory's lifecycle: a
//! soft-forgotten memory stays out of the postings, and its archive is
//! rebuilt under the new analyzer, so a later restore brings it back
//! searchable by the new analyzer's terms. The corpus token total after a
//! refile counts each live document once.

use super::*;

/// Files each word upper-cased: an analyzer whose terms differ from
/// `WordAnalyzer`'s for every word.
struct UpperWords;

impl LexicalAnalyzer for UpperWords {
    fn fingerprint(&self) -> AnalyzerFingerprint {
        AnalyzerFingerprint::new([0x33; 32])
    }

    fn terms(&self, text: &str, out: &mut Vec<String>) {
        out.extend(text.split_whitespace().map(str::to_uppercase));
    }
}

#[test]
fn a_soft_forgotten_memory_stays_unsearchable_through_a_refile_and_restores_under_the_new_analyzer()
{
    let fixture = Fixture::new();
    let kept = fixture.body_at(0, 81, "Alpha Beta");
    let forgotten = fixture.body_at(1, 82, "Alpha Gamma");
    fixture
        .commit_indexed_transaction(
            LSN,
            &fixture.encode_group(90, &[kept.clone(), forgotten.clone()]),
            &WordAnalyzer,
        )
        .unwrap();
    fixture
        .commit_indexed_transaction(
            LSN.next(),
            &fixture.forget_group(92, forgotten.memory_id, ForgetMode::Soft),
            &WordAnalyzer,
        )
        .unwrap();
    assert_eq!(fixture.memories_for("alpha"), vec![kept.memory_id]);
    let tokens = || {
        postings::postings_totals(&fixture.db.read_txn().unwrap())
            .unwrap()
            .tokens()
    };
    let live_tokens = tokens();

    let refile = LexicalIndexing::new(
        &UpperWords,
        &*fixture
            .db
            .subject_keys(crate::RowScope::new(
                NAMESPACE,
                fixture.pin.identity().space(),
            ))
            .unwrap(),
    )
    .refile_on_open(&fixture.db, NAMESPACE, fixture.pin.identity().space())
    .unwrap()
    .expect("a corpus filed under another analyzer is refiled");
    assert_eq!(refile.documents(), 2, "the live memory and the archive");
    assert_eq!(
        fixture.memories_for("ALPHA"),
        vec![kept.memory_id],
        "the soft-forgotten memory is not searchable after the refile"
    );
    assert!(fixture.memories_for("GAMMA").is_empty());
    assert!(fixture.memories_for("alpha").is_empty());
    assert_eq!(
        tokens(),
        live_tokens,
        "the refiled corpus counts the live document's tokens once"
    );

    let restore = stats_group(
        &fixture,
        94,
        vec![stats_lifecycle_op(&fixture, forgotten.memory_id, 95, None)],
    );
    fixture
        .commit_indexed_transaction(LSN.next().next(), &restore, &UpperWords)
        .unwrap();
    assert_eq!(
        fixture.memories_for("ALPHA"),
        vec![kept.memory_id, forgotten.memory_id],
        "the restore puts back the archive filed under the new analyzer"
    );
    assert_eq!(fixture.memories_for("GAMMA"), vec![forgotten.memory_id]);
}
