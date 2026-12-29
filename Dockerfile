# syntax=docker/dockerfile:1.7
#
# Brain — production container image.
#
# Multi-stage build:
#   1. `builder` compiles brain-server against
#      the Debian-bookworm Rust toolchain (Brain is Linux-only). Uses BuildKit cache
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
#   local and evaluation images (scripts/local-up.sh in the work tree):
#   docker build --build-arg CARGO_PROFILE=release-local --build-arg SCCACHE=1 -t brain:latest .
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
# The builder runs the exact Rust version rust-toolchain.toml pins.
FROM rust:1.100.1-bookworm AS rust-build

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

# SCCACHE=1 (local builds) compiles through sccache, its entries kept in the
# BuildKit cache mount brain-sccache, so a crate whose source, flags and
# environment are unchanged is not compiled again in any later build. The release
# binary is pinned and checked against the sha256 the release publishes
# (https://github.com/mozilla/sccache/releases/tag/v0.21.0).
ARG SCCACHE=0
RUN set -eu; [ "$SCCACHE" = 1 ] || exit 0; v=0.21.0; \
    case "$(uname -m)" in \
      aarch64) triple=aarch64-unknown-linux-musl; sum=3665b29aa28a6bf40eb13cbc559a0597822d3cf6c868015de1dacd8372266918 ;; \
      x86_64) triple=x86_64-unknown-linux-musl; sum=178e37c0b0d48f8f95f72b6ea9e1f2c1327be93822dc98de36d25c851dc65c80 ;; \
      *) echo "no sccache build for $(uname -m)" >&2; exit 1 ;; \
    esac; \
    curl -fsSL -o /tmp/sccache.tar.gz \
      "https://github.com/mozilla/sccache/releases/download/v${v}/sccache-v${v}-${triple}.tar.gz"; \
    echo "${sum}  /tmp/sccache.tar.gz" | sha256sum -c -; \
    tar -xzf /tmp/sccache.tar.gz -C /usr/local/cargo/bin --strip-components=1 "sccache-v${v}-${triple}/sccache"; \
    rm /tmp/sccache.tar.gz

COPY Cargo.toml Cargo.lock ./
COPY crates/ ./crates/

FROM rust-build AS builder
ARG CARGO_FEATURES=""
ARG GIT_COMMIT
# CARGO_PROFILE names the Cargo profile the binaries are built with: `release`
# for published images, `release-local` for local and evaluation images.
ARG CARGO_PROFILE=release
ARG SCCACHE=0

# BuildKit cache mounts keep ~/.cargo and target/ across image rebuilds.
# Each Cargo build recompiles workspace crates from the copied context and
# can reuse compiled third-party dependencies.
# Final binaries must be copied OUT of the cached target/ before the mount
# is unmounted, otherwise they vanish.
# The sccache mount is locked like the target, so one sccache server at a time
# owns its local cache. A stage that compiled nothing started no server; its
# stop step accepts only that refusal and fails on any other.
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/usr/local/cargo/git,sharing=locked \
    --mount=type=cache,target=/build/target,sharing=locked \
    --mount=type=cache,id=brain-sccache,target=/sccache,sharing=locked \
    set -eu; \
    if [ "$SCCACHE" = 1 ]; then export RUSTC_WRAPPER=sccache SCCACHE_DIR=/sccache SCCACHE_CACHE_SIZE=20G; fi; \
    cargo clean --workspace --profile "$CARGO_PROFILE"; \
    GIT_COMMIT="$GIT_COMMIT" cargo build --locked --profile "$CARGO_PROFILE" \
        -p brain-server \
        ${CARGO_FEATURES:+--features ${CARGO_FEATURES}}; \
    mkdir -p /out; \
    cp "target/$CARGO_PROFILE/brain-server" /out/; \
    if [ "$SCCACHE" = 1 ]; then \
      sccache --show-stats; \
      if stopped=$(sccache --stop-server 2>&1); then printf '%s\n' "$stopped"; \
      else case "$stopped" in \
        *"couldn't connect to server"*) echo "sccache: no server running: this stage compiled nothing" ;; \
        *) printf '%s\n' "$stopped" >&2; exit 1 ;; \
      esac; fi; \
    fi

FROM rust-build AS converter
ARG CARGO_PROFILE=release
ARG SCCACHE=0
RUN --mount=type=cache,target=/usr/local/cargo/registry,sharing=locked \
    --mount=type=cache,target=/usr/local/cargo/git,sharing=locked \
    --mount=type=cache,target=/build/target,sharing=locked \
    --mount=type=cache,id=brain-sccache,target=/sccache,sharing=locked \
    set -eu; \
    if [ "$SCCACHE" = 1 ]; then export RUSTC_WRAPPER=sccache SCCACHE_DIR=/sccache SCCACHE_CACHE_SIZE=20G; fi; \
    cargo build --locked --profile "$CARGO_PROFILE" -p brain-extraction-worker -p brain-extraction-convert; \
    mkdir -p /out; \
    cp "target/$CARGO_PROFILE/brain-extraction-worker" "target/$CARGO_PROFILE/brain-extraction-convert" /out/; \
    if [ "$SCCACHE" = 1 ]; then \
      sccache --show-stats; \
      if stopped=$(sccache --stop-server 2>&1); then printf '%s\n' "$stopped"; \
      else case "$stopped" in \
        *"couldn't connect to server"*) echo "sccache: no server running: this stage compiled nothing" ;; \
        *) printf '%s\n' "$stopped" >&2; exit 1 ;; \
      esac; fi; \
    fi

# ----------------------------------------------------------------------------
# Classifier model bundle
# ----------------------------------------------------------------------------
# Embedding is a network call to the endpoint `[embedder]` names, so no
# embedding weights are in this image. The extraction worker loads its
# model bundle on the first batch.
FROM scratch AS prepacked-extraction-model

FROM debian:bookworm-slim AS model

RUN apt-get update \
    && apt-get install -y --no-install-recommends ca-certificates curl python3 \
    && rm -rf /var/lib/apt/lists/*

COPY .devcontainer/bootstrap-model.sh .devcontainer/pack-gliner-encoder-f16.py /usr/local/bin/
ARG USE_PREPACKED_NER=0
RUN --mount=type=bind,from=prepacked-extraction-model,target=/prepacked-extraction-model \
    set -eu; \
    export BRAIN_NER_MODEL_PATH=/models/gliner2.5-multi-v1; \
    if [ "$USE_PREPACKED_NER" = 1 ]; then \
        mkdir -p "$BRAIN_NER_MODEL_PATH/encoder_config"; \
        cp /prepacked-extraction-model/model.safetensors /prepacked-extraction-model/tokenizer.json \
            /prepacked-extraction-model/tokenizer_config.json /prepacked-extraction-model/config.json "$BRAIN_NER_MODEL_PATH/"; \
        cp /prepacked-extraction-model/encoder_config/config.json "$BRAIN_NER_MODEL_PATH/encoder_config/"; \
        /usr/local/bin/bootstrap-model.sh --only ner --verify; \
    else \
        /usr/local/bin/bootstrap-model.sh --only ner; \
    fi

FROM model AS packed-model
RUN --mount=type=bind,from=converter,source=/out,target=/tools \
    set -eu; \
    source=/models/gliner2.5-multi-v1; \
    bundle=/out/gliner2.5-multi-v1; \
    mkdir -p /out; \
    /tools/brain-extraction-convert "$source/model.safetensors" "$bundle" /tools/brain-extraction-worker; \
    find "$bundle" -type d -exec chmod 0755 {} +; \
    find "$bundle" -type f -exec chmod 0444 {} +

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

COPY --from=builder /out/brain-server /usr/local/bin/
COPY --from=converter /out/brain-extraction-worker /usr/local/bin/
COPY config/docker.toml               /etc/brain/config.toml
COPY --from=packed-model /out/gliner2.5-multi-v1 /opt/brain/models/gliner2.5-multi-v1

USER brain
RUN find /opt/brain/models -type d -exec sh -ec 'for path do test -r "$path" && test -x "$path" || exit 1; done' sh {} + \
    && find /opt/brain/models -type f -exec sh -ec 'for path do test -r "$path" || exit 1; done' sh {} +
WORKDIR /var/lib/brain

# Two glibc malloc arenas: memory freed by any thread is reused, so RSS stays bounded.
ENV MALLOC_ARENA_MAX=2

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
