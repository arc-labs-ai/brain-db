//! A covered fetch scores all live points, including points outside graph reach.
use brain_core::{EntityId, MemoryId, Slot, StatementId};
use brain_index::hype_hnsw::HypeQuestionId;
use brain_index::{
    hype_default_params, statement_question_default_params, EntityHnswIndex, EntityHnswParams,
    HypeHnswIndex, StatementHnswIndex, StatementHnswParams, StatementQuestionHnswIndex, VECTOR_DIM,
};

const GROUP: usize = 40;

fn tied(n: usize) -> [f32; VECTOR_DIM] {
    let mut v = [0.0; VECTOR_DIM];
    v[0] = 0.8;
    v[n] = 0.6;
    v
}

fn query() -> [f32; VECTOR_DIM] {
    let mut v = [0.0; VECTOR_DIM];
    v[0] = 1.0;
    v
}

fn bytes(n: usize) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[15] = n as u8;
    b
}

fn orders() -> [Vec<usize>; 2] {
    [(1..=GROUP).collect(), (1..=GROUP).rev().collect()]
}

fn check<F: Fn(usize) -> Vec<usize>>(label: &str, build: impl Fn(&[usize]) -> F) {
    let expected: Vec<_> = (1..=GROUP).collect();
    for order in orders() {
        let search = build(&order);
        assert_eq!(
            search(3),
            expected[..3],
            "{label}: top three, first inserted {}",
            order[0]
        );
        assert_eq!(
            search(GROUP),
            expected,
            "{label}: full result, first inserted {}",
            order[0]
        );
    }
}

#[test]
fn entity_exact_cover() {
    check("entity", |order| {
        let mut idx = EntityHnswIndex::new(EntityHnswParams::default()).unwrap();
        for &n in order {
            idx.insert(EntityId::from_bytes(bytes(n)), &tied(n))
                .unwrap();
        }
        move |k| {
            idx.search(&query(), k)
                .unwrap()
                .iter()
                .map(|(id, _)| id.to_bytes()[15] as usize)
                .collect()
        }
    });
}

#[test]
fn statement_exact_cover() {
    check("statement", |order| {
        // The graph at M = 16 does not reach every equidistant point.
        let mut idx = StatementHnswIndex::new(StatementHnswParams {
            m: 16,
            ..StatementHnswParams::default()
        })
        .unwrap();
        for &n in order {
            idx.insert(StatementId::from_bytes(bytes(n)), &tied(n))
                .unwrap();
        }
        move |k| {
            idx.search(&query(), k)
                .unwrap()
                .iter()
                .map(|(id, _)| id.to_bytes()[15] as usize)
                .collect()
        }
    });
}

#[test]
fn statement_question_exact_cover() {
    check("statement-question", |order| {
        let mut idx = StatementQuestionHnswIndex::new(statement_question_default_params()).unwrap();
        for &n in order {
            idx.insert(StatementId::from_bytes(bytes(n)), Slot::Object, &tied(n));
        }
        move |k| {
            idx.search(&query(), k)
                .unwrap()
                .iter()
                .map(|(id, _, _)| id.to_bytes()[15] as usize)
                .collect()
        }
    });
}

#[test]
fn hype_exact_cover() {
    check("hype", |order| {
        let mut idx = HypeHnswIndex::new(hype_default_params()).unwrap();
        for &n in order {
            idx.insert(
                HypeQuestionId::new(MemoryId::pack(0, n as u64, 0), 1, 0),
                &tied(n),
            );
        }
        move |k| {
            idx.search(&query(), k, |_| Some(1))
                .unwrap()
                .iter()
                .map(|(q, _)| q.memory_id().slot() as usize)
                .collect()
        }
    });
}

#[test]
fn hype_covered_fetch_replaces_graph_scores() {
    let mut query = [0.0; VECTOR_DIM];
    query[..2].copy_from_slice(&[0.6, 0.8]);
    let mut point = [0.0; VECTOR_DIM];
    point[..3].copy_from_slice(&[-0.48, -0.64, 0.43]);
    let lower_scoring_point = query.map(|lane| -lane);
    let question = |n| HypeQuestionId::new(MemoryId::pack(0, n, 0), 1, 0);

    // With eight lower-scoring neighbors, the top hit comes from a narrow fetch.
    let mut narrow = HypeHnswIndex::new(hype_default_params()).unwrap();
    narrow.insert(question(1), &point);
    for n in 2..=9 {
        narrow.insert(question(n), &lower_scoring_point);
    }
    let graph = narrow.search(&query, 1, |_| Some(1)).unwrap();
    assert_eq!(graph[0].0, question(1));

    // Ties fill the narrow window and force a covered fetch.
    let mut tied = HypeHnswIndex::new(hype_default_params()).unwrap();
    for n in 1..=GROUP as u64 {
        tied.insert(question(n), &point);
    }
    let covered = tied.search(&query, GROUP, |_| Some(1)).unwrap();
    assert_eq!(covered.len(), GROUP);
    assert_eq!(covered[0].0, question(1));
    assert!(
        graph[0].1 > covered[0].1,
        "the graph score must be higher than the exact score for a stale hit to win"
    );

    let score_bits = |(hit, score): (HypeQuestionId, f32)| (hit.memory_id(), score.to_bits());
    let widened = tied.search(&query, 1, |_| Some(1)).unwrap();
    assert_eq!(
        widened.into_iter().map(score_bits).collect::<Vec<_>>(),
        [score_bits(covered[0])],
        "widening to a covered fetch must replace graph scores"
    );
}
