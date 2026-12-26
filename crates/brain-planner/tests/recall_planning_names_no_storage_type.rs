//! Recall planning reads only in-memory statistics. The planner's query
//! modules, the recall plan, its aggregate rule and the per-space planning
//! holder name no storage, transaction, inventory or key-source type, so a
//! plan cannot reach the store. The bind operator (`plan/recall/slots.rs`)
//! is execution code and is exempt, and so is the plan's re-export of it.

use std::fs;
use std::path::{Path, PathBuf};

const STORAGE_TYPES: [&str; 8] = [
    "redb",
    "ReadTransaction",
    "StoreRead",
    "RecordsPhaseSnapshot",
    "SlotInventory",
    "ScopedRecallInventory",
    "ResidentRecallRead",
    "MetadataDb",
];

fn crate_path(relative: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(relative)
}

fn is_test_file(path: &Path) -> bool {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("");
    name == "tests.rs" || name.ends_with("_tests.rs")
}

fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_files(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") && !is_test_file(&path) {
            out.push(path);
        }
    }
}

/// The source with comments, inline `#[cfg(test)]` modules and the plan's
/// facade re-export of the bind operator removed.
fn product_source(source: &str) -> String {
    let mut kept = String::new();
    let mut lines = source.lines().peekable();
    while let Some(line) = lines.next() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        if trimmed == "#[cfg(test)]" {
            let Some(next) = lines.peek() else { break };
            if next.trim_end().ends_with('{') {
                let mut depth = 0i64;
                for skipped in lines.by_ref() {
                    depth += skipped.matches('{').count() as i64;
                    depth -= skipped.matches('}').count() as i64;
                    if depth == 0 {
                        break;
                    }
                }
            }
            continue;
        }
        if trimmed.starts_with("pub use slots::{") {
            for skipped in lines.by_ref() {
                if skipped.trim_end().ends_with("};") {
                    break;
                }
            }
            continue;
        }
        let code = line.split("//").next().unwrap_or(line);
        kept.push_str(code);
        kept.push('\n');
    }
    kept
}

fn names(source: &str, name: &str) -> bool {
    source.match_indices(name).any(|(at, _)| {
        let before = source[..at].chars().next_back();
        let after = source[at + name.len()..].chars().next();
        let identifier = |c: char| c.is_alphanumeric() || c == '_';
        !before.is_some_and(identifier) && !after.is_some_and(identifier)
    })
}

#[test]
fn recall_planning_names_no_storage_type() {
    let mut files = Vec::new();
    rust_files(&crate_path("src/query"), &mut files);
    for relative in [
        "src/plan/recall.rs",
        "src/plan/recall/aggregate.rs",
        "src/executor/resident_space_records/planning.rs",
    ] {
        files.push(crate_path(relative));
    }
    assert!(files.len() > 3, "the query modules were not found");

    let mut found = Vec::new();
    for file in &files {
        let source = product_source(&fs::read_to_string(file).unwrap());
        for name in STORAGE_TYPES {
            if names(&source, name) {
                found.push(format!("{} names {name}", file.display()));
            }
        }
    }
    assert!(found.is_empty(), "{found:#?}");
}

#[test]
fn the_storage_type_guard_sees_product_code_only() {
    let product = product_source(
        "use redb::Database;\n\
         // StoreRead in a comment\n\
         pub use slots::{\n    SlotInventory,\n};\n\
         #[cfg(test)]\nmod tests;\n\
         fn plan() {}\n\
         #[cfg(test)]\nmod inline {\n    fn f() { let _ = MetadataDb::open(); }\n}\n",
    );
    assert!(names(&product, "redb"));
    assert!(!names(&product, "StoreRead"));
    assert!(!names(&product, "SlotInventory"));
    assert!(!names(&product, "MetadataDb"));
    assert!(names(&product, "plan"));
    assert!(!names("ResidentRecallReader", "ResidentRecallRead"));
}
