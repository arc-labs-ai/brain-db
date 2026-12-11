use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{ensure, Result};
use candle_core::{DType, Device};
use gliner_rs::{model::BoundaryModel, ExtractOptions, Schema};
use serde::Deserialize;

use brain_extraction_worker::load_q8_model;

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
        threshold: 0.75,
        include_spans: true,
        ..ExtractOptions::default()
    };
    let mut spans = BTreeSet::new();
    for (index, text) in PROBE_CORPUS.iter().enumerate() {
        let prediction: Prediction =
            serde_json::from_value(model.extract(text, &schema, &options)?)?;
        for (label, entities) in prediction.entities {
            spans.extend(
                entities
                    .into_iter()
                    .map(|span| (index, span.start, span.end, label.clone())),
            );
        }
    }
    Ok(spans)
}

pub fn verify(source: &Path, configs: &Path, converted: &Path) -> Result<()> {
    let reference = spans(BoundaryModel::load_checkpoint(
        configs,
        source,
        &Device::Cpu,
        DType::F16,
        None,
    )?)?;
    let quantized = spans(load_q8_model(configs, converted)?)?;
    let matched = reference.intersection(&quantized).count();
    let total = reference.union(&quantized).count();
    println!("W5 span agreement {matched}/{total}");
    ensure!(
        total > 0 && matched * 100 >= total * 99,
        "expected at least 99% span agreement"
    );
    Ok(())
}

#[test]
#[ignore = "requires the dense and converted extraction model checkpoints"]
fn q8_matches_f16_on_probe_corpus() -> Result<()> {
    let bundle = std::path::PathBuf::from(
        std::env::var_os("BRAIN_TEST_EXTRACTION_MODEL").expect("packed model directory"),
    );
    let source = std::path::PathBuf::from(
        std::env::var_os("BRAIN_TEST_EXTRACTION_REFERENCE").expect("dense reference checkpoint"),
    );
    verify(&source, &bundle, &bundle)
}
