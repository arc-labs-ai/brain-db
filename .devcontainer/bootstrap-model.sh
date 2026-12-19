#!/usr/bin/env bash
#
# Download the NER and reranker models:
#
#   1. NER model       — fastino/gliner2.5-multi-v1 (zero-shot boundary NER)
#   2. Reranker        — BAAI/bge-reranker-base (cross-encoder,
#                        BertForSequenceClassification, num_labels=1)
#                        — drives the W2.2 rerank pass
#
# GLiNER is zero-shot: labels are the active schema's entity-type
# qnames, passed per `predict()` call. No per-schema retraining,
# no OntoNotes relabel layer.
#
# brain-server requires the NER model on disk. An enabled reranker
# requires its model on disk or the shard refuses to start. This script
# downloads both by default; --no-rerank downloads only NER for
# configurations with `[rerank] enabled = false`.
#
# What it places where:
#
#   $XDG_DATA_HOME/brain/models/gliner2.5-multi-v1/
#                          ├── model.safetensors      (F16 encoder, F32 heads)
#                          ├── tokenizer.json
#                          ├── tokenizer_config.json
#                          ├── config.json
#                          └── encoder_config/config.json
#
#   $XDG_DATA_HOME/brain/models/bge-reranker-base/
#                          ├── config.json
#                          ├── tokenizer.json
#                          └── model.safetensors      (~1.1 GiB, BertForSequenceClassification fp32)
#
#   ($XDG_DATA_HOME defaults to $HOME/.local/share)
#
# Override destinations with $BRAIN_NER_MODEL_PATH and
# $BRAIN_RERANK_MODEL_DIR respectively. When set, brain-server uses
# the env value verbatim; otherwise it discovers these models at
# their XDG default locations.
#
# Usage:
#   ./.devcontainer/bootstrap-model.sh                  # NER + reranker (default)
#   ./.devcontainer/bootstrap-model.sh --only ner       # NER only
#   ./.devcontainer/bootstrap-model.sh --only rerank    # reranker only
#   ./.devcontainer/bootstrap-model.sh --no-rerank      # NER only; skip the ~1.1 GiB reranker
#   ./.devcontainer/bootstrap-model.sh --force          # re-download even if files exist
#   ./.devcontainer/bootstrap-model.sh --verify         # check existing files; no download

set -euo pipefail

# ---------------------------------------------------------------------------
# Model configuration. Each model is a named scope; selecting which
# scopes to process happens via --only.
# ---------------------------------------------------------------------------

configure_rerank() {
  MODEL_KEY="rerank"
  MODEL_REPO="BAAI/bge-reranker-base"
  MODEL_NAME="bge-reranker-base"
  HF_BASE="https://huggingface.co/${MODEL_REPO}/resolve/main"
  FILES_REMOTE=(config.json tokenizer.json model.safetensors)
  FILES_VERIFY=("${FILES_REMOTE[@]}")
  WEIGHT_FLOOR=100000000

  if [[ -n "${BRAIN_RERANK_MODEL_DIR:-}" ]]; then
    DEST="${BRAIN_RERANK_MODEL_DIR}"
  elif [[ -n "${XDG_DATA_HOME:-}" ]]; then
    DEST="${XDG_DATA_HOME}/brain/models/${MODEL_NAME}"
  else
    DEST="${HOME}/.local/share/brain/models/${MODEL_NAME}"
  fi

  ENV_NAME="BRAIN_RERANK_MODEL_DIR"
  ENV_VALUE="${BRAIN_RERANK_MODEL_DIR:-}"
}

configure_ner() {
  MODEL_KEY="ner"
  MODEL_NAME="gliner2.5-multi-v1"
  DEST="${BRAIN_NER_MODEL_PATH:-${XDG_DATA_HOME:-${HOME}/.local/share}/brain/models/${MODEL_NAME}}"
  ENV_NAME="BRAIN_NER_MODEL_PATH"
  ENV_VALUE="${BRAIN_NER_MODEL_PATH:-}"
}

# ---------------------------------------------------------------------------
# Flags.
# ---------------------------------------------------------------------------

FORCE=0
VERIFY_ONLY=0
ONLY=""
EXCLUDE_RERANK=0
i=0
args=("$@")
while [[ $i -lt $# ]]; do
  arg="${args[$i]}"
  case "$arg" in
    --force)  FORCE=1 ;;
    --verify) VERIFY_ONLY=1 ;;
    --no-rerank) EXCLUDE_RERANK=1 ;;
    --only)
      i=$((i + 1))
      if [[ $i -ge $# ]]; then
        echo "error: --only requires an argument (ner | rerank)" >&2
        exit 2
      fi
      ONLY="${args[$i]}"
      case "$ONLY" in
        ner|rerank) ;;
        *)
          echo "error: --only must be 'ner' or 'rerank', got: $ONLY" >&2
          exit 2
          ;;
      esac
      ;;
    -h|--help)
      grep -E '^# ' "$0" | sed -e 's/^# //' -e 's/^#$//'
      exit 0
      ;;
    *)
      echo "error: unknown flag: $arg" >&2
      echo "use --help for usage" >&2
      exit 2
      ;;
  esac
  i=$((i + 1))
done

SCOPES=()
if [[ -z "$ONLY" || "$ONLY" == "ner" ]];    then SCOPES+=(ner);    fi
# Download the reranker by default. --no-rerank selects NER only;
# --only rerank selects the reranker alone.
if [[ "$ONLY" == "rerank" ]] || { [[ -z "$ONLY" ]] && [[ "$EXCLUDE_RERANK" -eq 0 ]]; }; then
  SCOPES+=(rerank)
fi

# ---------------------------------------------------------------------------
# Tooling preflight.
# ---------------------------------------------------------------------------

require_tool() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "error: $1 is required but not found in PATH" >&2
    case "$1" in
      curl) echo "install with: apt-get install curl  /  apk add curl  /  brew install curl" >&2 ;;
    esac
    exit 1
  fi
}

if [[ "$VERIFY_ONLY" -eq 0 ]]; then
  require_tool curl
fi

# ---------------------------------------------------------------------------
# Helpers.
# ---------------------------------------------------------------------------

file_size() {
  stat -c %s "$1" 2>/dev/null || stat -f %z "$1"
}

run_ner() {
  require_tool python3
  local script_dir
  script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
  python3 - "${DEST}" "${VERIFY_ONLY}" "${FORCE}" "${script_dir}/pack-gliner-encoder-f16.py" <<'PYTHON'
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REPOSITORY = "fastino/gliner2.5-multi-v1"
REVISION = "7b005274e82da37dcf1f5fd9d6a2ef413c6a004c"
WEIGHTS = "model.safetensors"
SOURCE_WEIGHTS_SHA256 = "c1ff4ec0bc00031c15530b8f3c33d3677f27949e6a0cb52e1247a6224b6c5395"
FILES = {
    "config.json": "3e4a96bf01da1094180f2d8998411c1a9fd6e2ae4b5b3e4bc6950318cee95bb7",
    "encoder_config/config.json": "fa4f9ef2903b5369ab172333aae4574e6a476511d7465845cf59f8360ee18716",
    "tokenizer.json": "c62446df87ae18ec98b133f8f84fc449a07cc89bbf8ef192a4cb5f9c53777a7a",
    "tokenizer_config.json": "0bf3ea0873234bd9bfdd3853c440395009ac6365a925b91654daed5396d655e1",
    "model.safetensors": "ae49c521c58e572d47eb724709af97cf9fa1adbc6f9352a47c78b322ae1bae3b"
}


def verify_bundle(directory, sync_files=False):
    if (directory / "encoder_config").is_symlink():
        raise ValueError(f"encoder_config must be a directory in {directory}")
    for relative, expected in FILES.items():
        file = directory / relative
        if not file.is_file() or file.is_symlink():
            raise ValueError(f"{relative} is missing or is not a regular model file in {directory}")
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"{relative} has a SHA-256 mismatch in {directory}")
            if sync_files:
                os.fsync(stream.fileno())


def sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def download_bundle(staging, source_weights):
    base = f"https://huggingface.co/{REPOSITORY}/resolve/{REVISION}"
    for relative in FILES:
        target = source_weights if relative == WEIGHTS else staging / relative
        target.parent.mkdir(exist_ok=True)
        print(f"  → {relative}", flush=True)
        try:
            subprocess.run(
                ["curl", "--disable", "--fail", "--location", "--retry", "3",
                 "--retry-delay", "2", "--connect-timeout", "15", "--max-time", "300",
                 "--proto", "=https", "--proto-redir", "=https", "--progress-bar",
                 "--output", str(target), f"{base}/{relative}"],
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            raise ValueError(f"download failed for {relative} (curl exit {exc.returncode})") from exc


def publish_bundle(staging, destination):
    previous = None
    if os.path.lexists(destination):
        # An existing valid bundle has the exact same bytes and is never moved.
        backup = Path(tempfile.mkdtemp(prefix=f".{destination.name}.invalid-", dir=destination.parent))
        previous = backup / destination.name
        os.rename(destination, previous)
    try:
        os.rename(staging, destination)
    except OSError:
        if previous is not None:
            os.rename(previous, destination)
            previous.parent.rmdir()
        raise
    sync_directory(destination.parent)
    if previous is not None:
        print(f"  Previous invalid bundle preserved at: {previous}")


def install_bundle(destination, force, packer):
    destination.parent.mkdir(parents=True, exist_ok=True)
    lock_path = destination.parent / f".{destination.name}.bootstrap.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        installed = False
        try:
            verify_bundle(destination)
            installed = True
        except ValueError as exc:
            if os.path.lexists(destination):
                print(f"  Existing model needs repair: {exc}", file=sys.stderr)
        if installed and not force:
            return

        print(f"downloading {REPOSITORY}@{REVISION} → {destination}", flush=True)
        with tempfile.TemporaryDirectory(prefix=f".{destination.name}.stage-",
                                         dir=destination.parent) as scratch:
            staging = Path(scratch) / "model"
            staging.mkdir()
            source_weights = Path(scratch) / "source.safetensors"
            download_bundle(staging, source_weights)
            try:
                subprocess.run(
                    [sys.executable, packer, str(source_weights), str(staging / WEIGHTS),
                     "--source-sha256", SOURCE_WEIGHTS_SHA256,
                     "--output-sha256", FILES[WEIGHTS]],
                    check=True,
                )
            except subprocess.CalledProcessError as exc:
                raise ValueError(f"deterministic encoder packing failed (exit {exc.returncode})") from exc
            source_weights.unlink()
            verify_bundle(staging, sync_files=not installed)
            if not installed:
                sync_directory(staging / "encoder_config")
                sync_directory(staging)
                publish_bundle(staging, destination)


destination = Path(os.path.abspath(sys.argv[1]))
if not destination.name:
    sys.exit("error: GLiNER destination must be a model directory")
try:
    if sys.argv[2] == "1":
        verify_bundle(destination)
    else:
        install_bundle(destination, force=sys.argv[3] == "1", packer=sys.argv[4])
except (OSError, ValueError) as exc:
    sys.exit(f"error: GLiNER2.5 artifact install/verification failed: {exc}")
print(f"verified {REPOSITORY}@{REVISION} (F16 encoder): {destination}")
PYTHON
}

verify_scope() {
  echo "verifying ${MODEL_KEY} model files in: ${DEST}"
  local missing=()
  for f in "${FILES_VERIFY[@]}"; do
    if [[ -f "${DEST}/${f}" ]]; then
      echo "  ✓ ${f} ($(du -h "${DEST}/${f}" | cut -f1))"
    else
      echo "  ✗ ${f} (missing)"
      missing+=("$f")
    fi
  done
  if [[ ${#missing[@]} -eq 0 ]]; then
    return 0
  fi
  echo
  echo "missing ${#missing[@]} file(s) in ${MODEL_KEY}; re-run without --verify to download." >&2
  return 1
}

download_scope() {
  mkdir -p "${DEST}"
  echo "downloading ${MODEL_REPO} → ${DEST}"
  echo
  for entry in "${FILES_REMOTE[@]}"; do
    local local_name remote_path
    if [[ "${entry}" == *=* ]]; then
      local_name="${entry%%=*}"
      remote_path="${entry#*=}"
    else
      local_name="${entry}"
      remote_path="${entry}"
    fi
    local target="${DEST}/${local_name}"
    if [[ -f "${target}" && "${FORCE}" -eq 0 ]]; then
      echo "  ✓ ${local_name} already present (use --force to re-download)"
      continue
    fi
    local url="${HF_BASE}/${remote_path}"
    echo "  → ${local_name}"
    if ! curl --fail --location --retry 3 --retry-delay 2 \
              --progress-bar \
              --output "${target}" "${url}"; then
      echo "error: download failed for ${local_name}" >&2
      echo "  url: ${url}" >&2
      echo "  target: ${target}" >&2
      rm -f "${target}"
      exit 1
    fi
  done

  echo
  echo "verifying download:"
  for entry in "${FILES_REMOTE[@]}"; do
    local local_name="${entry%%=*}"
    if [[ -f "${DEST}/${local_name}" ]]; then
      echo "  ✓ ${local_name} ($(file_size "${DEST}/${local_name}") bytes)"
    fi
  done

  local weight_size
  weight_size=$(file_size "${DEST}/model.safetensors")
  if [[ "${weight_size}" -lt "${WEIGHT_FLOOR}" ]]; then
    echo
    echo "warning: model.safetensors is only ${weight_size} bytes; expected > ${WEIGHT_FLOOR}." >&2
    echo "the download likely failed silently. inspect ${DEST}/model.safetensors" >&2
    echo "and re-run with --force." >&2
    exit 1
  fi
}

print_start_hint() {
  echo
  echo "${MODEL_KEY} model ready at: ${DEST}"
  if [[ -n "${ENV_VALUE}" ]]; then
    echo "  ${ENV_NAME}=${ENV_VALUE} (explicit override active)"
  else
    echo "  Brain will auto-discover this model at startup. No env var needed."
  fi
}

# ---------------------------------------------------------------------------
# Main.
# ---------------------------------------------------------------------------

ANY_MISSING=0
for scope in "${SCOPES[@]}"; do
  "configure_${scope}"
  if [[ "$scope" == "ner" ]]; then
    if [[ "$VERIFY_ONLY" -eq 1 ]]; then
      run_ner || ANY_MISSING=1
    else
      run_ner
    fi
  elif [[ "$VERIFY_ONLY" -eq 1 ]]; then
    verify_scope || ANY_MISSING=1
  else
    download_scope
  fi
done

if [[ "$VERIFY_ONLY" -eq 1 ]]; then
  if [[ "${ANY_MISSING}" -eq 0 ]]; then
    echo
    echo "all required files present."
    exit 0
  else
    exit 1
  fi
fi

echo
echo "models ready. start brain-server:"
for scope in "${SCOPES[@]}"; do
  "configure_${scope}"
  print_start_hint
done
echo
echo "  ./target/release/brain-server"
