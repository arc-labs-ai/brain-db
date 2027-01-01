//! Generated writes and replies through the native owner and its durable queue.

use std::collections::BTreeMap;
use std::time::Duration;

use brain_protocol::{StatementObjectWire, StatementValueWire, StatementView};
use serde_json::{json, Value};

use super::{
    super::{Composition, Fact, Kind, Reply, Role, Time, Values},
    Lab, Memory, Setup, WRITE_DEADLINE,
};

const PROPERTY: &str = "operating mode";

#[derive(Clone, Copy, Debug)]
enum Workload {
    Independent(usize),
    Conflicting,
    Restating,
    Refusal,
    Restart,
}

struct Write {
    memory: Memory,
    composition: Composition,
    replies: Vec<Reply>,
    latency: Duration,
}

fn generate(workload: Workload) -> (Vec<String>, Vec<Write>) {
    let count = match workload {
        Workload::Independent(count) => count,
        Workload::Conflicting | Workload::Restating | Workload::Refusal | Workload::Restart => 6,
    };
    let holders = match workload {
        Workload::Independent(_) | Workload::Refusal => count,
        Workload::Conflicting | Workload::Restating | Workload::Restart => 2,
    };
    let names: Vec<_> = (0..holders).map(|key| format!("Sensor{key:04}")).collect();
    let writes = (0..count)
        .map(|index| {
            let holder = &names[index % holders];
            let restates = matches!(workload, Workload::Restating) && index == holders;
            let value = format!("mode{:04}", if restates { 0 } else { index });
            let text = format!("{holder} recorded {value} in sample {index}.");
            let day = format!("2025-01-{:02}", index + 1);
            let fact = Fact::new(&text, "record mode", "state an operating mode")
                .subject(Role::named(holder, Kind::Thing))
                .object(Role::literal(&value))
                .at(Time::as_of(&day));
            let initial = if restates {
                fact.clone().property("mode setting", Values::One)
            } else if matches!(workload, Workload::Independent(_)) {
                fact.clone()
            } else {
                fact.clone().property(PROPERTY, Values::One)
            };
            let composition = Composition::new().fact(initial).name(holder, Kind::Thing);
            let mut replies = vec![composition.reply()];
            if restates {
                replies.push(
                    Composition::new()
                        .fact(fact.citing(PROPERTY))
                        .name(holder, Kind::Thing)
                        .reply(),
                );
            }
            if matches!(workload, Workload::Refusal) && index == 0 {
                replies = vec![Reply::Status(400)];
            }
            let latency = match (workload, index) {
                (Workload::Restart, _) => Duration::from_millis(300),
                (Workload::Conflicting | Workload::Restating, 0) => Duration::from_millis(120),
                (_, _) => Duration::from_millis(20),
            };
            Write {
                memory: Memory::new(text).said_on("2025-01-01"),
                composition,
                replies,
                latency,
            }
        })
        .collect();
    (names, writes)
}

async fn observe(workload: Workload, pipelined: bool) -> (u64, Vec<String>) {
    let (holders, writes) = generate(workload);
    let mut lab = Lab::boot(
        Setup::default()
            .without_generated_links()
            .compose_attempts(1),
    )
    .await;
    let mut acked = Vec::with_capacity(writes.len());
    for write in &writes {
        lab.record(&write.memory, &write.composition);
        lab.composer
            .record_in_turn(&write.memory.text, write.replies.clone());
        lab.composer.delay(&write.memory.text, write.latency);
        let ack = lab.encode(&write.memory).await;
        if pipelined {
            acked.push(ack);
        } else {
            lab.follow(ack).await;
        }
    }
    if pipelined && matches!(workload, Workload::Restart) {
        tokio::time::timeout(WRITE_DEADLINE, async {
            while !writes
                .iter()
                .any(|write| lab.composer.calls_for(&write.memory.text) > 0)
            {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("a provider call is in flight");
        assert!(lab.status().await.extraction_pending > 0);
        lab = lab.pause().await.reopen().await;
    }
    if pipelined {
        lab.follow_all(acked).await;
    }
    let status = lab.status().await;
    assert!(status.settled, "{workload:?}");
    assert_eq!(status.settled_through_lsn, status.accepted_write_lsn);
    assert_eq!(
        status.failed_writes,
        u64::from(matches!(workload, Workload::Refusal))
    );

    if matches!(workload, Workload::Restating) {
        assert_eq!(
            lab.composer.calls_for(&writes[2].memory.text),
            2,
            "{pipelined}"
        );
    }
    let mut snapshot = Vec::new();
    for (index, holder) in holders.iter().enumerate() {
        if matches!(workload, Workload::Refusal) && index == 0 {
            continue;
        }
        let entity = lab.entity(holder).await;
        let claims = lab.claims_of(entity.entity_id).await;
        assert!(!claims.is_empty(), "{holder}");
        let object = |claim: &StatementView| -> Value {
            match &claim.object {
                StatementObjectWire::Value(StatementValueWire::Text(text)) => json!(text),
                StatementObjectWire::EntityRef(_) => {
                    json!(claim.object_caption.name.as_ref().expect("named value"))
                }
                value => panic!("expected a generated value, got {value:?}"),
            }
        };
        let values: BTreeMap<_, _> = claims
            .iter()
            .map(|claim| (claim.statement_id, object(claim)))
            .collect();
        snapshot.extend(claims.iter().map(|claim| {
            json!({
                "holder": holder,
                "predicate": claim.predicate,
                "object": object(claim),
                "kind": claim.kind,
                "affirmed": claim.polarity == brain_core::nodes::Polarity::Positive,
                "state": claim.state,
                "superseded_by": values.get(&claim.superseded_by),
                "supersedes": values.get(&claim.supersedes),
                "chain_root": values.get(&claim.chain_root),
                "version": claim.version,
            })
            .to_string()
        }));
    }
    snapshot.sort_unstable();
    lab.stop().await;
    (status.failed_writes, snapshot)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn generated_ingest_reaches_the_same_state_serially_and_in_a_pipeline() {
    for workload in [
        Workload::Independent(2),
        Workload::Independent(11),
        Workload::Conflicting,
        Workload::Restating,
        Workload::Refusal,
        Workload::Restart,
    ] {
        assert_eq!(
            observe(workload, false).await,
            observe(workload, true).await,
            "{workload:?}",
        );
    }
}

/// A stop while a memory's composition is in flight is the owner's
/// shutdown, not the memory's failure: allowed one compose attempt, the
/// memory stays queued through the restart, composes again once reopened
/// and settles with its fact, and no write counts as failed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_restart_with_a_composition_in_flight_fails_no_write() {
    let holder = "Sensor0000";
    let text = format!("{holder} recorded mode0000 in sample 0.");
    let fact = Fact::new(&text, "record mode", "state an operating mode")
        .subject(Role::named(holder, Kind::Thing))
        .object(Role::literal("mode0000"))
        .at(Time::as_of("2025-01-01"))
        .property(PROPERTY, Values::One);
    let composition = Composition::new().fact(fact).name(holder, Kind::Thing);
    let memory = Memory::new(text.clone()).said_on("2025-01-01");
    let mut lab = Lab::boot(
        Setup::default()
            .without_generated_links()
            .compose_attempts(1),
    )
    .await;
    lab.record(&memory, &composition);
    lab.composer.record(&text, composition.reply());
    lab.composer.delay(&text, Duration::from_secs(3));
    let ack = lab.encode(&memory).await;
    tokio::time::timeout(WRITE_DEADLINE, async {
        while lab.composer.calls_for(&text) == 0 {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("a provider call is in flight");

    let mut lab = lab.pause().await.reopen().await;
    lab.follow(ack).await;
    let status = lab.status().await;
    assert!(status.settled);
    assert_eq!(status.failed_writes, 0);
    assert_eq!(lab.composer.calls_for(&text), 2);
    let entity = lab.entity(holder).await;
    assert!(!lab.claims_of(entity.entity_id).await.is_empty());
    lab.stop().await;
}
