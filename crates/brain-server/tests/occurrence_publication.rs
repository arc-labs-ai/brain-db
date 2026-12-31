#![cfg(target_os = "linux")]

mod support_compose;
mod support_derived;
mod support_exchange;
#[allow(dead_code, unused_imports)]
mod support_extraction_provider;
mod support_harness;
mod support_occurrence;

use brain_core::nodes::StructuralSlot;
use brain_core::MemoryId;
use brain_server::config;
use support_derived::{active_records, Subscription};
use support_occurrence::*;

/// The byte span of `needle`, quoted once in `text`.
fn span_of(text: &str, needle: &str) -> (u32, u32) {
    let start = text.find(needle).expect("quoted name");
    assert_eq!(text.matches(needle).count(), 1, "{needle} is quoted once");
    (start as u32, (start + needle.len()) as u32)
}

#[tokio::test]
async fn occurrences_replay_without_model_calls_and_forget_withdraws_them() {
    let path = tempfile::tempdir().expect("isolated storage");
    let (provider, script) = provider().await;
    let (server, mut client) = boot(path.path(), &provider).await;
    create(&server, &mut client, SPACE).await;
    server.stop().await;
    let (_, records) = active_records(path.path(), SPACE, None);
    let checkpoint = path.path().join("before-occurrences.redb");
    std::fs::copy(&records, &checkpoint).expect("checkpoint before publication");

    let (server, mut client) = boot(path.path(), &provider).await;
    let mut events = Subscription::open(&server, SPACE).await;
    let both = "A. Alice catalogued amber and B. Bruno catalogued jade.";
    let catalogued = write(
        &mut client,
        &mut events,
        &script,
        SPACE,
        both,
        vec![
            fact("A. Alice catalogued amber", "A. Alice", "amber"),
            fact("B. Bruno catalogued jade", "B. Bruno", "jade"),
        ],
    )
    .await;
    let report = "A. Alice confirmed the amber entry.";
    let confirmed = write(
        &mut client,
        &mut events,
        &script,
        SPACE,
        report,
        vec![fact(report, "A. Alice", "the amber entry")],
    )
    .await;
    let alice = entity(&mut client, SPACE, "A. Alice").await;
    let bruno = entity(&mut client, SPACE, "B. Bruno").await;
    let completions = provider.completions();
    server.stop().await;

    let before = occurrences(path.path(), SPACE, catalogued, alice);
    let mut cited: Vec<_> = before
        .iter()
        .map(|(origin, slot, span)| (origin.memory_id(), *slot, *span))
        .collect();
    cited.sort_unstable_by_key(|row| (row.0, row.1 as u8));
    let mut expected = vec![
        (
            catalogued,
            StructuralSlot::Subject,
            span_of(both, "A. Alice"),
        ),
        (
            confirmed,
            StructuralSlot::Subject,
            span_of(report, "A. Alice"),
        ),
    ];
    expected.sort_unstable_by_key(|row| (row.0, row.1 as u8));
    assert_eq!(cited, expected, "one subject witness per citing fact");
    let bruno_before = occurrences(path.path(), SPACE, catalogued, bruno);
    assert_eq!(bruno_before.len(), 1);
    assert_eq!(bruno_before[0].0.memory_id(), catalogued);
    assert_ne!(
        bruno_before[0].0, before[0].0,
        "each fact of a memory is its own assertion"
    );
    assert_eq!(bruno_before[0].2, span_of(both, "B. Bruno"));

    std::fs::copy(&checkpoint, &records).expect("rewind records to force WAL replay");
    let (server, _) = boot(path.path(), &provider).await;
    server.stop().await;
    assert_eq!(occurrences(path.path(), SPACE, catalogued, alice), before);
    assert_eq!(
        occurrences(path.path(), SPACE, catalogued, bruno),
        bruno_before
    );
    assert_eq!(
        provider.completions(),
        completions,
        "replay re-extracts nothing"
    );

    let (server, mut client) = boot(path.path(), &provider).await;
    client.forget(SPACE, SUBJECT, u128::from(catalogued)).await;
    let answer = recall(&mut client, "catalogued amber").await;
    assert!(answer
        .memories
        .iter()
        .all(|hit| hit.memory_id != u128::from(catalogued)));
    server.stop().await;
    let after: Vec<MemoryId> = occurrences(path.path(), SPACE, catalogued, alice)
        .iter()
        .map(|(origin, _, _)| origin.memory_id())
        .collect();
    assert_eq!(
        after,
        [confirmed],
        "FORGET withdraws the source's witnesses"
    );
    assert!(occurrences(path.path(), SPACE, catalogued, bruno).is_empty());
}

#[tokio::test]
async fn occurrences_stay_in_their_space_and_a_deduplicated_write_adds_none() {
    let path = tempfile::tempdir().expect("isolated storage");
    let (provider, script) = provider().await;
    let (server, mut client) = boot(path.path(), &provider).await;
    create(&server, &mut client, SPACE).await;
    create(&server, &mut client, SIBLING).await;
    let mut events = Subscription::open(&server, SPACE).await;
    let mut sibling_events = Subscription::open(&server, SIBLING).await;
    let mut sources = Vec::new();
    for (text, other) in [
        ("A. Alice catalogues for B. Bruno.", "B. Bruno"),
        ("A. Alice catalogues for D. Dina.", "D. Dina"),
    ] {
        sources.push(
            write(
                &mut client,
                &mut events,
                &script,
                SPACE,
                text,
                vec![fact(text, "A. Alice", other)],
            )
            .await,
        );
    }
    let text = "A. Alice catalogues for E. Ezra.";
    let sibling_source = write(
        &mut client,
        &mut sibling_events,
        &script,
        SIBLING,
        text,
        vec![fact(text, "A. Alice", "E. Ezra")],
    )
    .await;
    let calls = provider.completions();
    let retry = client
        .encode(SPACE, SUBJECT, "A. Alice catalogues for D. Dina.")
        .await;
    assert!(retry.was_deduplicated);
    let alice = entity(&mut client, SPACE, "A. Alice").await;
    let bruno = entity(&mut client, SPACE, "B. Bruno").await;
    let sibling_alice = entity(&mut client, SIBLING, "A. Alice").await;
    server.stop().await;
    assert_eq!(provider.completions(), calls);

    let holder = occurrences(path.path(), SPACE, sources[0], alice);
    let mut cited: Vec<_> = holder
        .iter()
        .map(|(origin, slot, _)| (origin.memory_id(), *slot))
        .collect();
    cited.sort_unstable_by_key(|row| (row.0, row.1 as u8));
    let mut expected = vec![
        (sources[0], StructuralSlot::Subject),
        (sources[1], StructuralSlot::Subject),
    ];
    expected.sort_unstable_by_key(|row| (row.0, row.1 as u8));
    assert_eq!(cited, expected);
    let object: Vec<_> = occurrences(path.path(), SPACE, sources[0], bruno)
        .into_iter()
        .map(|(origin, slot, _)| (origin.memory_id(), slot))
        .collect();
    assert_eq!(object, [(sources[0], StructuralSlot::Object)]);

    assert_ne!(alice, sibling_alice, "each space grounds its own entity");
    assert!(occurrences(path.path(), SPACE, sources[0], sibling_alice).is_empty());
    let sibling: Vec<_> = occurrences(path.path(), SIBLING, sibling_source, sibling_alice)
        .into_iter()
        .map(|(origin, _, _)| origin.memory_id())
        .collect();
    assert_eq!(sibling, [sibling_source]);
}
