# syntax=docker/dockerfile:1.7
#
# Brain — production container image.
#
# Multi-stage build:
#   1. `builder` compiles brain-server against the Debian-bookworm
#      Rust toolchain (Brain is Linux-only). Uses BuildKit cache
#      mounts so repeated builds reuse the cargo registry + target dir.
#   2. `runtime` is debian:bookworm-slim (glibc — candle's tensor
#      kernels and io_uring's helper libs both expect it). Adds
#      ca-certificates, tini (PID 1 → clean SIGTERM propagation to
#      brain-server), and curl (used by HEALTHCHECK). The classifier
#      model ships in the image, so nothing is downloaded at runtime;
#      embedding is a network call to the configured endpoint.
#
# Build:
#   docker build -t brain:latest .
#
# Run:
#   io_uring syscalls are blocked by Docker's default seccomp profile, and each
#   shard reactor pins its rings in locked memory, so both flags are mandatory
#   for the server to start.
#   docker run -d --name brain \
#     --security-opt seccomp=unconfined --ulimit memlock=-1 \
#     -p 8080:8080 -p 9091:9091 \
#     -v brain-data:/var/lib/brain/data \
#     -v brain-destruction-log:/var/lib/brain/destruction-log \
#     brain:latest

# ----------------------------------------------------------------------------
# Builder
# ----------------------------------------------------------------------------
FROM rust:1-bookworm AS builder

ARG CARGO_FEATURES=""

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        pkg-config \
        cmake \
    && rm -rf /var/lib/apt/lists/*

# candle's f16 matmul kernels reach aarch64 half-precision SIMD through inline
# assembly that the assembler only accepts when half-precision data processing
# is enabled, so the arm64 leg of the multi-arch build cannot compile without
# this flag. Scoped to the aarch64 triple because it is meaningless on x86_64
# and both architectures build from this file; `+fp16` rather than a raised
# target-cpu because the kernels pick themselves by runtime CPU detection and
# the published image must still run on pre-v8.2 aarch64 hardware.
ENV CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUSTFLAGS="-C target-feature=+fp16"

COPY Cargo.toml Cargo.lock ./
COPY crates/ ./crates/

ARG GIT_COMMIT

# BuildKit cache mounts keep ~/.cargo and target/ across image rebuilds.
# Each Cargo build recompiles workspace crates from the copied context and
# can reuse compiled third-party dependencies.
# Final binaries must be copied OUT of the cached target/ before the mount
# is unmounted, otherwise they vanish.
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/usr/local/cargo/git,sharing=locked \
    --mount=type=cache,target=/build/target,sharing=locked \
    cargo clean --workspace --release \
 && GIT_COMMIT="$GIT_COMMIT" cargo build --release \
        -p brain-server \
        ${CARGO_FEATURES:+--features ${CARGO_FEATURES}} \
 && mkdir -p /out \
 && cp target/release/brain-server /out/

# ----------------------------------------------------------------------------
# In-process models
# ----------------------------------------------------------------------------
# Embedding is a network call to the endpoint `[embedder]` names, so no
# embedding weights are in this image. The classifier runs in process and the
# server cannot start without it, so its weights are downloaded here.
FROM debian:bookworm-slim AS model

# GLiNER is the classifier tier of the extractor pipeline and is mandatory.
# A shard with a missing classifier model fails at
# boot rather than extracting with a weaker pipeline, because a server that
# reports itself healthy while silently degrading every write is the worse
# outcome. Bundling the weights therefore makes the stock image bootable at all.
# The weights are GLiNER's own; the tokenizer, backbone config and SPM come from
# the DeBERTa-v3-small the model was trained on.
ARG NER_MODEL_REPO=urchade/gliner_small-v2.1
# Not microsoft/deberta-v3-small: that repo ships only spm.model +
# tokenizer_config.json, and the `tokenizers` crate needs a JSON tokenizer.
# microsoft/.../tokenizer.json is a 404. onnx-community mirrors the same
# tokenizer in the fast JSON form, which is what bootstrap-model.sh uses.
ARG NER_TOKENIZER_REPO=onnx-community/deberta-v3-small
ARG NER_MODEL_REV=main
ARG NER_MODEL_DIR=/models/gliner-small-v2.1

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl python3 \
    && rm -rf /var/lib/apt/lists/*

RUN set -eux; \
    mkdir -p "$NER_MODEL_DIR"; \
    ner="https://huggingface.co/${NER_MODEL_REPO}/resolve/${NER_MODEL_REV}"; \
    tok="https://huggingface.co/${NER_TOKENIZER_REPO}/resolve/${NER_MODEL_REV}"; \
    for f in pytorch_model.bin gliner_config.json; do \
        curl -fsSL --retry 5 --retry-delay 2 -o "${NER_MODEL_DIR}/${f}" "${ner}/${f}"; \
    done; \
    for f in tokenizer.json config.json spm.model; do \
        curl -fsSL --retry 5 --retry-delay 2 -o "${NER_MODEL_DIR}/${f}" "${tok}/${f}"; \
    done; \
    size="$(stat -c%s "${NER_MODEL_DIR}/pytorch_model.bin")"; \
    test "$size" -gt 10000000 || { echo "NER weights too small: ${size} bytes" >&2; exit 1; }; \
    head -c4 "${NER_MODEL_DIR}/gliner_config.json" | grep -q '{' || { echo "gliner_config.json is not JSON" >&2; exit 1; }

# The <<ENT>> / <<SEP>> marker tokens must exist IN tokenizer.json. The loader
# resolves them with token_to_id and fails with MissingToken if absent — it
# does not add them (classifier/gliner/mod.rs:631). <<ENT>> is the per-label
# pool position the head reads when computing label embeddings, so without the
# patch the classifier cannot load at all. This mirrors patch_gliner_tokenizer
# in .devcontainer/bootstrap-model.sh, including its refusal to clobber an id
# that is already taken by different content.
RUN python3 - "${NER_MODEL_DIR}/tokenizer.json" <<'PATCH'
import json, sys
path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    tok = json.load(f)
REQUIRED = [(128001, "<<ENT>>"), (128002, "<<SEP>>")]
added = tok.setdefault("added_tokens", [])
by_id = {a["id"]: a for a in added}
for tid, content in REQUIRED:
    if tid in by_id:
        if by_id[tid]["content"] != content:
            sys.exit(f"id={tid} taken by {by_id[tid]['content']!r}; refusing to clobber")
        continue
    clash = next((a for a in added if a["content"] == content), None)
    if clash is not None:
        sys.exit(f"{content!r} already at id={clash['id']}, expected {tid}")
    added.append({"id": tid, "content": content, "single_word": False,
                  "lstrip": False, "rstrip": False, "normalized": True,
                  "special": False})
added.sort(key=lambda a: a["id"])
tok["added_tokens"] = added
with open(path, "w", encoding="utf-8") as f:
    json.dump(tok, f, ensure_ascii=False)
    f.write("\n")
ids = {a["content"]: a["id"] for a in added}
assert ids.get("<<ENT>>") == 128001 and ids.get("<<SEP>>") == 128002, ids
print("patched tokenizer.json:", {k: v for k, v in ids.items() if k.startswith("<<")})
PATCH

# Runtime
# ----------------------------------------------------------------------------
FROM debian:bookworm-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        tini \
        curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 10001 brain \
    && useradd  --system --uid 10001 --gid brain \
                --home-dir /var/lib/brain --shell /usr/sbin/nologin brain \
    && mkdir -p /var/lib/brain/data /var/lib/brain/destruction-log /etc/brain \
    && chown -R brain:brain /var/lib/brain

COPY --from=builder /out/brain-server /usr/local/bin/brain-server
COPY config/docker.toml               /etc/brain/config.toml
COPY --from=model --chown=brain:brain /models /opt/brain/models

USER brain
WORKDIR /var/lib/brain

# Data plane (binary wire protocol) + public HTTP (/healthz, /readyz, /metrics).
# `admin_addr` (default 9092 — /v1/* routes) is loopback-only by
# config and is not EXPOSEd: reach it via `docker exec brain ...`.
EXPOSE 8080 9091

# Two volumes, and they must not be the same one. /var/lib/brain/data carries
# the rows and, under it, the keystore that is the only key to them: memory
# text is sealed with no plaintext fallback, so data outliving its keys is
# data nothing can read. /var/lib/brain/destruction-log is the destruction
# log's replica, which exists to outlive the store it proves against.
#
# The classifier model ships in the image at /opt/brain/models and is not
# written at runtime, so it needs no volume.
VOLUME ["/var/lib/brain/data", "/var/lib/brain/destruction-log"]

# tini reaps zombies and propagates SIGTERM cleanly so `docker stop`
# triggers brain-server's graceful shutdown rather than a 10 s kill.
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/brain-server"]
CMD ["--config", "/etc/brain/config.toml"]

# /readyz on the public HTTP port gates container health on shard readiness.
HEALTHCHECK --interval=10s --timeout=3s --start-period=30s --retries=3 \
    CMD curl -fsS http://127.0.0.1:9091/readyz || exit 1
