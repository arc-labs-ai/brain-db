# GLiNER2.5 inference

Brain uses `fastino/gliner2.5-multi-v1` for local zero-shot named-entity recognition.
The classifier runs the DeBERTa-v3 multilingual boundary model on CPU through
Candle and `gliner-rs`. The packaged checkpoint stores encoder weights in F16
and task-head weights in F32. The extraction worker loads the configured model on the first batch and
runs inference on its CPU pool.

A prediction carries the prompt label, the exact source text, a half-open
UTF-8 byte range and confidence. The extractor binds the returned label to
its active-schema label ID. A default label such as `person` is span evidence.
A user label may also identify an entity type declared in that space. A schema
change supplies the updated labels on the next extraction cycle.

## Classifier interface

```rust
use std::path::PathBuf;

use brain_extractors::{ClassifierConfig, ClassifierModel, LocalClassifier};

let config = ClassifierConfig::with_model_path(PathBuf::from("/models/gliner2.5-multi-v1"));
let model = LocalClassifier::load(&config)?;
let spans = model.predict(
    "Alice Wong works at Acme Corp.",
    &["named person", "named organisation or group"],
)?;
```

`ClassifierModel::predict_batch` returns one result vector per input in input
order. `ClassifiedSpan.char_start` and `char_end` denote byte offsets.

## Inference bounds

- The default confidence threshold is 0.75. The built-in extractor also
  applies its schema `confidence_threshold` during projection.
- Each native inference window fits within 384 encoded subtokens, including
  the prompt. Long texts use overlapping windows. Each forward pass also
  observes limits for text bytes and padded batch size. A tokenizer word
  that exceeds a window limit is visited in consecutive UTF-8 chunks. An
  entity wider than one model context cannot be returned as a single span.
- The classifier passes every active schema label. It divides prompts by
  their encoded token budget and reserves room for text in each group. A
  label that cannot fit in a prompt by itself produces a named inference error.
- For overlapping predictions with the same label, the highest-confidence
  span wins. Predictions are returned in source byte-range order.

The installer, bundle layout and real-model smoke command are described in
[Bundled NER setup](bundled-ner.md).

[GLiNER paper](https://arxiv.org/abs/2311.08526)
