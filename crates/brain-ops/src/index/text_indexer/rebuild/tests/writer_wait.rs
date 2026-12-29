//! A rebuild waits for a lexical writer exactly as long as the pool's holders
//! take to give an idle one back: one commit interval, the longest a holder
//! sleeps before it sees the request. Past that every writer is busy and the
//! rebuild is refused instead of waiting on a fixed timer.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::time::{Duration, Instant};

use super::*;

fn writers(release_bound: Duration) -> brain_index::WriterPermits {
    brain_index::WriterPermits::new(1, release_bound)
}

fn index_contents(path: &Path) -> BTreeMap<OsString, Vec<u8>> {
    fs::read_dir(path)
        .unwrap()
        .map(|entry| {
            let entry = entry.unwrap();
            (entry.file_name(), fs::read(entry.path()).unwrap())
        })
        .collect()
}

#[test]
fn a_rebuild_whose_writers_stay_busy_is_refused_after_one_commit_interval() {
    let dir = TempDir::new().unwrap();
    let metadata = fresh_metadata(dir.path());
    let dirs = lexical_dirs(&dir);
    rebuild_memory_text(&dirs, home(), &metadata).expect("seed the live index");
    let live = brain_index::LexicalDirs::dir(&*dirs, home(), LexicalScope::MemoryText).unwrap();
    let before = index_contents(&live);
    let staged = path_with_suffix(&live, brain_index::tantivy_shard::REBUILD_SUFFIX);
    let backup = path_with_suffix(&live, brain_index::TANTIVY_BACKUP_SUFFIX);
    let interval = Duration::from_millis(40);
    let writers = writers(interval);
    let busy = writers.try_acquire().expect("the only writer");
    let refused = dirs.snapshot(home(), &metadata, |snapshot| {
        super::super::rebuild_memory_text(&*dirs, &writers, snapshot)
    });
    let Err(RebuildError::WriterUnavailable { waited }) = refused else {
        panic!("expected a busy-writer refusal, got {refused:?}");
    };
    assert!(
        waited >= interval,
        "gave up after {waited:?}, before one interval"
    );
    assert!(
        waited < interval * 10,
        "waited {waited:?}, far past the {interval:?} the holders need"
    );
    assert!(
        writers.release_requested(),
        "the holders were asked to release"
    );
    assert_eq!(
        (
            staged.try_exists().unwrap(),
            backup.try_exists().unwrap(),
            index_contents(&live),
        ),
        (false, false, before),
        "a refused rebuild leaves the live index untouched and creates no swap directories"
    );
    drop(busy);
}

#[test]
fn a_writer_given_back_while_a_rebuild_waits_is_taken_at_once() {
    let dir = TempDir::new().unwrap();
    let metadata = fresh_metadata(dir.path());
    let dirs = lexical_dirs(&dir);
    let interval = Duration::from_secs(30);
    let writers = writers(interval);
    let busy = writers.try_acquire().expect("the only writer");
    let started = Instant::now();
    let holder = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        drop(busy);
    });
    let report = dirs
        .snapshot(home(), &metadata, |snapshot| {
            super::super::rebuild_memory_text(&*dirs, &writers, snapshot)
        })
        .expect("the returned writer serves the rebuild");
    holder.join().unwrap();
    assert_eq!(report.rows_processed, 0);
    assert!(
        started.elapsed() < interval / 2,
        "the return woke the rebuild, not the bound"
    );
    assert_eq!(writers.available(), 1, "the rebuild gave its writer back");
}
