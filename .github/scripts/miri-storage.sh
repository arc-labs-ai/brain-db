#!/usr/bin/env bash
# Runs brain-storage's unsafe code under Miri: the tests of every module whose
# unsafe Miri can interpret, and nothing else.
#
# Usage (from the repository root): .github/scripts/miri-storage.sh [--check]
#   --check  only verifies the classification below and exits.
#
# Every brain-storage source file containing unsafe code is classified here,
# exactly once:
# - MIRI_TESTED: "<file>=<test filter>"; the filter's tests run under Miri.
# - NOT_MODELLED: files whose unsafe is mmap, fallocate, openat, fsync or
#   other syscalls Miri cannot execute; their tests are gated
#   `#[cfg(all(test, not(miri)))]` and run natively in Build & test.
# A file with unsafe code that is in neither list fails the job, so new
# unsafe code is classified when it is added.
set -euo pipefail

readonly SRC="crates/brain-storage/src"

MIRI_TESTED="
arena/slot.rs=arena::slot::
"

NOT_MODELLED="
arena/file.rs
page_source.rs
reflink.rs
space_generation_io.rs
space_stage.rs
vector_index.rs
wal/repair.rs
wal/segment.rs
wal/wal.rs
"

classified() {
  local file="$1" entry hits=0
  for entry in $MIRI_TESTED; do
    [ "${entry%%=*}" = "$file" ] && hits=$((hits + 1))
  done
  for entry in $NOT_MODELLED; do
    [ "$entry" = "$file" ] && hits=$((hits + 1))
  done
  echo "$hits"
}

status=0
unsafe_files="$(grep -rlE '^[^/]*\bunsafe[[:space:]]*(\{|impl\b|fn\b|extern\b|trait\b)' \
  "$SRC" --include='*.rs' | sed "s|^$SRC/||" | LC_ALL=C sort)"
for file in $unsafe_files; do
  case "$(classified "$file")" in
    1) ;;
    0) echo "::error file=$SRC/$file::unsafe code is not classified in $0" >&2; status=1 ;;
    *) echo "::error file=$SRC/$file::classified more than once in $0" >&2; status=1 ;;
  esac
done
for entry in $MIRI_TESTED; do
  [ -f "$SRC/${entry%%=*}" ] || { echo "::error::$0 names missing file ${entry%%=*}" >&2; status=1; }
done
for entry in $NOT_MODELLED; do
  [ -f "$SRC/$entry" ] || { echo "::error::$0 names missing file $entry" >&2; status=1; }
done
[ "$status" -eq 0 ] || exit "$status"

if [ "${1:-}" = "--check" ]; then
  echo "every unsafe file in $SRC is classified"
  exit 0
fi

filters=()
for entry in $MIRI_TESTED; do
  filters+=("${entry#*=}")
done
exec cargo +nightly miri test -p brain-storage --lib -- "${filters[@]}"
