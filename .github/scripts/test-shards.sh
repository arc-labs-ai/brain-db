#!/usr/bin/env bash
# The CI test shards. Every workspace package's test binaries belong to exactly
# one group; the build job archives each group once with cargo-nextest, and
# every group runs as PARTITIONS hash partitions of its archive, one job each.
# Doc tests are not nextest's and run in their own job over the whole workspace.
#
# Usage (from the repository root):
#   test-shards.sh matrix               the test job's strategy matrix as JSON:
#                                       one {group, partition, total} per shard
#   test-shards.sh groups              the group names, one per line
#   test-shards.sh filter GROUP         the nextest filterset selecting GROUP's
#                                       test binaries
#   test-shards.sh check                from `cargo metadata` alone (no build):
#                                       every lib, bin and test target `cargo
#                                       test --lib --bins --tests` runs is in
#                                       exactly one group, no group names an
#                                       unknown package or is empty, and every
#                                       group's partitions 1..N are each a shard
#   test-shards.sh check-archives DIR   after the build: every test binary the
#                                       workspace builds is in exactly one
#                                       archive DIR/nextest-<group>.tar.zst
#
# SHARD_GROUPS lines are "<group> <partitions> <packages...>". `*` stands for every
# workspace member no other group names, so a new crate lands in that group.
set -euo pipefail

SHARD_GROUPS="
server 5 brain-server
rest 3 *
"

die() {
  echo "test-shards: $*" >&2
  exit 1
}

[ "$#" -ge 1 ] || die "usage: $(basename "$0") matrix | groups | filter GROUP | check | check-archives DIR"
command -v python3 >/dev/null || die "python3 is required"

cmd="$1"
shift

# Every subcommand evaluates the same table in one place.
shards() {
  python3 - "$SHARD_GROUPS" "$@" <<'PY'
import json
import subprocess
import sys

table, cmd, args = sys.argv[1], sys.argv[2], sys.argv[3:]


def fail(message):
    sys.stderr.write("test-shards: " + message + "\n")
    sys.exit(1)


groups = []
for line in table.strip().splitlines():
    fields = line.split()
    if len(fields) < 3 or not fields[1].isdigit() or int(fields[1]) < 1:
        fail("malformed group line: " + line)
    groups.append({"name": fields[0], "total": int(fields[1]), "packages": fields[2:]})

names = [g["name"] for g in groups]
if len(set(names)) != len(names):
    fail("a group name appears twice")
rest = [g for g in groups if "*" in g["packages"]]
if len(rest) > 1:
    fail("more than one group claims the remaining packages (*)")
named = {}
for g in groups:
    for p in g["packages"]:
        if p == "*":
            continue
        if p in named:
            fail("package %s is in groups %s and %s" % (p, named[p], g["name"]))
        named[p] = g["name"]


def filterset(group):
    own = [p for p in group["packages"] if p != "*"]
    others = sorted(p for p, n in named.items() if n != group["name"])
    clauses = ["package(%s)" % p for p in own]
    if "*" in group["packages"]:
        rest_clause = "all()" if not others else "not (%s)" % " | ".join(
            "package(%s)" % p for p in others)
        clauses.append(rest_clause)
    return " | ".join(clauses)


def matrix():
    return [{"group": g["name"], "partition": k, "total": g["total"]}
            for g in groups for k in range(1, g["total"] + 1)]


def group_of(package):
    if package in named:
        return named[package]
    return rest[0]["name"] if rest else None


def nextest_binaries():
    # The same target selection as the build job's archives, so cargo reuses
    # that build instead of compiling anything.
    out = subprocess.run(
        ["cargo", "nextest", "list", "--workspace", "--lib", "--bins", "--tests",
         "--locked", "--cargo-quiet", "--list-type", "binaries-only",
         "--message-format", "json"],
        stdout=subprocess.PIPE)
    if out.returncode != 0:
        fail("cargo nextest list failed")
    return set(json.loads(out.stdout)["rust-binaries"])


def archived_binaries(path):
    # The archive's binaries-metadata.json names exactly the binaries it holds.
    tar = subprocess.run(
        ["tar", "--zstd", "--occurrence=1", "-xOf", path,
         "target/nextest/binaries-metadata.json"],
        stdout=subprocess.PIPE)
    if tar.returncode != 0:
        fail("cannot read the binary list of archive " + path)
    return set(json.loads(tar.stdout)["rust-binaries"])


if cmd == "matrix":
    print(json.dumps({"include": matrix()}, separators=(",", ":")))

elif cmd == "groups":
    print("\n".join(names))

elif cmd == "filter":
    if len(args) != 1 or args[0] not in names:
        fail("filter takes one of: " + ", ".join(names))
    print(filterset(next(g for g in groups if g["name"] == args[0])))

elif cmd == "check":
    meta = json.loads(subprocess.run(
        ["cargo", "metadata", "--no-deps", "--format-version", "1"],
        check=True, stdout=subprocess.PIPE).stdout)
    members = [p for p in meta["packages"] if p["id"] in set(meta["workspace_members"])]
    member_names = {p["name"] for p in members}
    for p, g in sorted(named.items()):
        if p not in member_names:
            fail("group %s names %s, which is not a workspace member" % (g, p))

    lib_kinds = {"lib", "rlib", "dylib", "cdylib", "staticlib", "proc-macro"}
    per_group = {n: 0 for n in names}
    targets = doctests = 0
    errors = []
    for package in sorted(members, key=lambda p: p["name"]):
        for t in package["targets"]:
            kinds = set(t["kind"])
            # `--lib` and `--bins` select those targets; `--tests` adds every
            # other target whose manifest keeps `test = true`.
            selected = bool(kinds & lib_kinds) or "bin" in kinds or t.get("test", False)
            if kinds & lib_kinds and t.get("doctest", False):
                doctests += 1
            if not selected or "custom-build" in kinds:
                continue
            targets += 1
            label = "%s %s %s" % (package["name"], "/".join(sorted(kinds)), t["name"])
            owners = [n for n in names if group_of(package["name"]) == n]
            if len(owners) != 1:
                errors.append("%s is in %d groups" % (label, len(owners)))
                continue
            per_group[owners[0]] += 1
    for n, count in per_group.items():
        if count == 0:
            errors.append("group %s holds no test target" % n)
    shards = matrix()
    for g in groups:
        got = sorted(s["partition"] for s in shards if s["group"] == g["name"])
        if got != list(range(1, g["total"] + 1)):
            errors.append("group %s partitions are %s" % (g["name"], got))
    if errors:
        fail("\n  ".join(["test targets are not each in exactly one shard group:"] + errors))
    print("%d test targets of %d packages, each in exactly one group: %s; "
          "%d shards; %d library doc-test targets run in the Doc tests job"
          % (targets, len(members),
             ", ".join("%s %d" % (n, c) for n, c in per_group.items()),
             len(shards), doctests))

elif cmd == "check-archives":
    if len(args) != 1:
        fail("check-archives takes the archive directory")
    built = nextest_binaries()
    seen = {}
    errors = []
    for n in names:
        for binary in archived_binaries("%s/nextest-%s.tar.zst" % (args[0], n)):
            if binary in seen:
                errors.append("%s is in archives %s and %s" % (binary, seen[binary], n))
            seen[binary] = n
    for binary in sorted(built - set(seen)):
        errors.append("%s is in no archive" % binary)
    for binary in sorted(set(seen) - built):
        errors.append("%s is archived but not built by the workspace" % binary)
    if errors:
        fail("\n  ".join(["test binaries are not each in exactly one archive:"] + errors))
    print("%d test binaries, each in exactly one archive: %s" % (
        len(built), ", ".join("%s %d" % (n, sum(1 for v in seen.values() if v == n))
                              for n in names)))

else:
    fail("unknown command " + cmd)
PY
}

shards "$cmd" "$@"
