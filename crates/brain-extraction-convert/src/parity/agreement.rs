use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{ensure, Context, Result};
use candle_core::{DType, Device};
use gliner_rs::{model::BoundaryModel, ExtractOptions, Schema};
use serde::Deserialize;

use super::worker;

const THRESHOLD: f32 = 0.75;

const PROBE_LABELS: &[&str] = &["Person", "Organization", "Location", "Date"];
const PROBE_CORPUS: &[&str] = &[
    "In April 2024, Maya Patel joined Northstar Labs in Toronto.",
    "On Monday, Luis Ortega visited the University of Lisbon.",
    "Angela Merkel met Emmanuel Macron in Paris.",
    "María García trabaja en Cruz Roja en Madrid desde 2021.",
    "Léa Martin a rencontré Paul Leroy à Lyon le 12 juin.",
    "张伟于2023年在北京加入清华大学。",
    "زار أحمد القاهرة في يناير 2024.",
    "At 09:30 the team moved the notebook to a different shelf.",
    "Acme Robotics and Redwood Systems opened offices in Dublin and Berlin.",
    "When Jordan moved to Jordan, Jordan Lee stayed in Boston.",
];

type LabeledSpan = (usize, usize, usize, String);

#[derive(Deserialize)]
struct Prediction {
    entities: BTreeMap<String, Vec<Span>>,
}

#[derive(Deserialize)]
struct Span {
    start: usize,
    end: usize,
}

fn spans(model: BoundaryModel) -> Result<BTreeSet<LabeledSpan>> {
    let schema = Schema::new().entities(PROBE_LABELS.iter().copied());
    let options = ExtractOptions {
        threshold: THRESHOLD,
        include_spans: true,
        ..ExtractOptions::default()
    };
    let mut spans = BTreeSet::new();
    for (index, text) in PROBE_CORPUS.iter().enumerate() {
        let prediction: Prediction =
            serde_json::from_value(model.extract(text, &schema, &options)?)?;
        let offsets: Vec<_> = text
            .char_indices()
            .map(|(byte, _)| byte)
            .chain([text.len()])
            .collect();
        for (label, entities) in prediction.entities {
            for span in entities {
                let start = *offsets
                    .get(span.start)
                    .context("invalid reference span start")?;
                let end = *offsets
                    .get(span.end)
                    .context("invalid reference span end")?;
                spans.insert((index, start, end, label.clone()));
            }
        }
    }
    Ok(spans)
}

pub fn verify(
    source: &Path,
    configs: &Path,
    converted: &Path,
    binary: &Path,
) -> Result<(usize, usize)> {
    let reference = spans(BoundaryModel::load_checkpoint(
        configs,
        source,
        &Device::Cpu,
        DType::F16,
        None,
    )?)?;
    let quantized: BTreeSet<_> =
        worker::probe(binary, converted, PROBE_LABELS, PROBE_CORPUS, THRESHOLD)?
            .into_iter()
            .enumerate()
            .flat_map(|(index, item)| {
                item.spans
                    .into_iter()
                    .map(move |span| (index, span.start, span.end, span.label))
            })
            .collect();
    let matched = reference.intersection(&quantized).count();
    let total = reference.union(&quantized).count();
    ensure!(
        total > 0 && matched * 100 >= total * 99,
        "expected at least 99% span agreement, got {matched}/{total}"
    );
    Ok((matched, total))
}

#[test]
#[ignore = "requires the extraction worker binary and model checkpoints"]
fn q8_matches_f16_on_probe_corpus() -> Result<()> {
    let bundle = std::path::PathBuf::from(
        std::env::var_os("BRAIN_TEST_EXTRACTION_MODEL").expect("packed model directory"),
    );
    let source = std::path::PathBuf::from(
        std::env::var_os("BRAIN_TEST_EXTRACTION_REFERENCE").expect("dense reference checkpoint"),
    );
    let binary = std::path::PathBuf::from(
        std::env::var_os("BRAIN_TEST_EXTRACTION_WORKER").expect("extraction worker binary"),
    );
    let (matched, total) = verify(&source, &bundle, &bundle, &binary)?;
    println!("W5 span agreement {matched}/{total}");
    Ok(())
}
