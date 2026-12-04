# Bundled GLiNER2.5 Multi

The built-in `brain:gliner` extractor uses `fastino/gliner2.5-multi-v1` at
revision `7b005274e82da37dcf1f5fd9d6a2ef413c6a004c`. The image installs it at
`/opt/brain/models/gliner2.5-multi-v1`. Brain validates the bundle during
startup and refuses readiness if it cannot load. The default acceptance
threshold is 0.75. [Pinned Fastino checkpoint](https://huggingface.co/fastino/gliner2.5-multi-v1/tree/7b005274e82da37dcf1f5fd9d6a2ef413c6a004c)

## Install or verify the model

Run from the Brain DB repository root.

```bash
./.devcontainer/bootstrap-model.sh --only ner
./.devcontainer/bootstrap-model.sh --only ner --verify
```

The installer verifies SHA-256 for the downloaded assets. It packs the encoder
weights as F16, preserves the F32 task heads and verifies the packed output
hash before publishing. Packing uses the Python standard library. The
classifier runs natively in the server process.

The default directory is `$XDG_DATA_HOME/brain/models/gliner2.5-multi-v1`,
using `$HOME/.local/share` when `XDG_DATA_HOME` is unset. Set
`BRAIN_NER_MODEL_PATH` to choose another installation directory. To use that
directory at runtime, set `[extractors.classifier] model_path` or
`BRAIN__EXTRACTORS__CLASSIFIER__MODEL_PATH`.

```text
gliner2.5-multi-v1/
├── model.safetensors
├── config.json
├── encoder_config/
│   └── config.json
├── tokenizer.json
└── tokenizer_config.json
```

The packed `model.safetensors` is 594,387,300 bytes. The native loader requires
the weights, both model config files and `tokenizer.json`. The installer
retains the official `tokenizer_config.json` alongside them. The startup
fingerprint is derived with BLAKE3 from the four files consumed by the
classifier and logged with the loaded bundle path.

## Smoke test

On Linux, point the focused real-model test at an installed bundle.

```bash
BRAIN_NER_MODEL_PATH="${XDG_DATA_HOME:-$HOME/.local/share}/brain/models/gliner2.5-multi-v1" \
    cargo test --locked -p brain-extractors --lib -- \
    classifier::model::boundary::tests::installed_model_batches_exact_unicode_and_empty_rows --ignored
```

The test checks that batch rows stay aligned and that predicted byte ranges
select their exact text in Unicode source input. See [Inference bounds](gliner.md#inference-bounds)
for long text and schema label handling.
