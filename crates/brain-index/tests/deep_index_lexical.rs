//! Deep lexical-index tests: one space's tantivy indexes, read back through
//! the production retriever and the encrypted directory they live in.
//!
//! Guarantees this file proves (or, for an `#[ignore = "bug: …"]` test,
//! states as the correct behaviour the code does not yet have):
//!
//! - `merges`: a memory read that races commits and the background merges
//!   they trigger never fails, and once the writer is idle every committed
//!   document is readable.
//! - `token_length`: a memory holding an over-long token is still reachable
//!   by its other words, and by the over-long token itself.
//! - `open_status`: a committed index missing one of its segment files opens
//!   as needing a rebuild, never `Ready`.
//! - `swap_recovery`: reopening a space whose live index is `Ready` with a
//!   completed rebuild beside it leaves no swap directory behind and serves
//!   the completed rebuild.
//! - `sealed_files`: a file written through `EncryptedDirectory` reads back
//!   byte-for-byte at every chunk boundary, out-of-bounds reads are refused,
//!   and a file missing a sealed chunk or its end record is refused at open.
//! - `query_syntax`: a query term that spells tantivy query syntax (`AND`,
//!   `>5`, `/usr/`, `a=b`, `x<y`) matches the documents holding it literally
//!   in both scopes, and nothing else.
//!
//! The oracle is the data: each test commits a known document set (at most
//! 25 documents) and reads back which of those documents a query returns.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use ::brain_index;
use brain_core::{MemoryId, NamespaceId, SpaceId, StatementId};
use brain_index::tantivy_shard::{create_fresh, EncryptedDirectory, LexicalCoverage};
use brain_index::{
    build_analyzer, memory_text_schema, schema_payload_json, IndexStatus, LexicalDirs,
    LexicalError, LexicalIndexes, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig,
    LexicalScope, RankedItemId, SpaceAddress, SpaceLexical, TantivyLexicalRetriever, WriterPermits,
    BRAIN_TOKENIZER_NAME, DEFAULT_RESIDENT_SPACES, TANTIVY_BACKUP_SUFFIX, TANTIVY_REBUILD_SUFFIX,
};
use tantivy::{Index, IndexWriter, TantivyDocument};
use tempfile::TempDir;

#[path = "support/lexical.rs"]
mod support;

use support::TestDirs;

const NS: NamespaceId = NamespaceId::SYSTEM;

fn space_id(raw: u8) -> SpaceId {
    SpaceId::from([raw; 16])
}

fn address(raw: u8) -> SpaceAddress {
    SpaceAddress::new(NS, space_id(raw))
}

fn heap() -> usize {
    usize::try_from(brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES).expect("heap fits usize")
}

fn registry(root: &Path) -> Arc<LexicalIndexes> {
    Arc::new(LexicalIndexes::new(
        Arc::new(TestDirs::at(root)),
        DEFAULT_RESIDENT_SPACES,
        WriterPermits::new(
            4,
            std::time::Duration::from_millis(brain_core::worker_defaults::TEXT_INDEX_COMMIT_MS),
        ),
    ))
}

fn memory_id(n: u64) -> MemoryId {
    MemoryId::pack(0, n, 0)
}

fn memory_doc(index: &Index, id: MemoryId, text: &str) -> TantivyDocument {
    let schema = index.schema();
    let mut doc = TantivyDocument::default();
    doc.add_bytes(
        schema.get_field("memory_id").expect("memory_id"),
        &id.raw().to_be_bytes(),
    );
    doc.add_text(schema.get_field("text").expect("text"), text);
    doc
}

/// Commit `docs` into the space's memory index with a coverage stamp, the way
/// the indexer does, so the commit bumps the reader generation.
fn commit_memories(lexical: &SpaceLexical, docs: &[(u64, &str)]) {
    let handle = &lexical.memory_text;
    let mut writer: IndexWriter = handle
        .index
        .writer_with_num_threads(1, heap())
        .expect("writer");
    for (n, text) in docs {
        writer
            .add_document(memory_doc(&handle.index, memory_id(*n), text))
            .expect("add");
    }
    handle
        .commit_memory(&mut writer, LexicalCoverage::Complete(docs.len() as u64))
        .expect("commit");
    writer.wait_merging_threads().expect("merges finish");
}

fn memory_query(term: &str) -> LexicalQuery {
    LexicalQuery {
        terms: vec![term.to_owned()],
        ..Default::default()
    }
}

fn memory_hits(
    retriever: &TantivyLexicalRetriever,
    space: u8,
    term: &str,
) -> Result<Vec<u64>, LexicalError> {
    let hits = retriever.retrieve(
        NS,
        &[space_id(space)],
        &memory_query(term),
        LexicalScope::MemoryText,
        &LexicalRetrieverConfig::default(),
    )?;
    let mut slots: Vec<u64> = hits
        .into_iter()
        .map(|item| match item.id {
            RankedItemId::Memory(id) => id.slot(),
            other => panic!("memory scope returned {other:?}"),
        })
        .collect();
    slots.sort_unstable();
    Ok(slots)
}

/// How many documents in `index` hold `word` in their `text` field.
fn text_hits(index: &Index, word: &str) -> usize {
    index
        .tokenizers()
        .register(BRAIN_TOKENIZER_NAME, build_analyzer());
    let text = index.schema().get_field("text").expect("text");
    let reader = index.reader().expect("reader");
    let query = tantivy::query::QueryParser::for_index(index, vec![text])
        .parse_query(word)
        .expect("parse");
    reader
        .searcher()
        .search(
            &query,
            &tantivy::collector::TopDocs::with_limit(32).order_by_score(),
        )
        .expect("search")
        .len()
}

fn with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let name = path.file_name().expect("leaf").to_string_lossy();
    path.with_file_name(format!("{name}{suffix}"))
}

fn admission_at(
    dirs: &TestDirs,
    path: PathBuf,
    space: SpaceAddress,
    scope: LexicalScope,
) -> brain_index::tantivy_shard::KeyedLexicalDirectory {
    let owner = dirs
        .generation(space)
        .expect("generation")
        .expect("fixture generation");
    support::admission(path, space, scope, owner, owner).expect("admission")
}

mod merges {
    use super::*;

    /// Single-document commits made by one writer. The default
    /// `LogMergePolicy` merges once eight similar segments exist, so this
    /// many commits run several background merges.
    const COMMITS: u64 = 25;
    /// The most reads the reader thread makes, so the test is bounded even
    /// if the writer stalls.
    const MAX_READS: usize = 200_000;

    #[test]
    fn a_read_racing_commits_and_merges_never_fails() {
        let dir = TempDir::new().expect("tempdir");
        let indexes = registry(dir.path());
        let lexical = indexes.get(address(1)).expect("open");
        let retriever = Arc::new(TantivyLexicalRetriever::new(Arc::clone(&indexes)));

        let stop = Arc::new(AtomicBool::new(false));
        let reader = {
            let retriever = Arc::clone(&retriever);
            let stop = Arc::clone(&stop);
            std::thread::spawn(move || {
                let mut failures = Vec::new();
                let mut reads = 0;
                while reads < MAX_READS && (reads == 0 || !stop.load(Ordering::Acquire)) {
                    reads += 1;
                    if let Err(error) = memory_hits(&retriever, 1, "merge") {
                        failures.push(error.to_string());
                    }
                }
                (reads, failures)
            })
        };

        let handle = &lexical.memory_text;
        let mut writer: IndexWriter = handle
            .index
            .writer_with_num_threads(1, heap())
            .expect("writer");
        for n in 1..=COMMITS {
            writer
                .add_document(memory_doc(
                    &handle.index,
                    memory_id(n),
                    &format!("merge document {n}"),
                ))
                .expect("add");
            handle
                .commit_memory(&mut writer, LexicalCoverage::Complete(n))
                .expect("commit");
        }
        writer.wait_merging_threads().expect("merges finish");
        stop.store(true, Ordering::Release);
        let (reads, failures) = reader.join().expect("reader thread");

        assert!(reads > 0, "the reader ran");
        assert!(
            failures.is_empty(),
            "{} of {reads} reads failed; first: {:?}",
            failures.len(),
            failures.first()
        );
        let all: Vec<u64> = (1..=COMMITS).collect();
        assert_eq!(
            memory_hits(&retriever, 1, "merge").expect("idle read"),
            all,
            "every committed document is readable once the writer is idle"
        );
    }

    #[test]
    fn every_document_survives_the_merges_its_commits_trigger() {
        let dir = TempDir::new().expect("tempdir");
        let indexes = registry(dir.path());
        let lexical = indexes.get(address(2)).expect("open");
        let handle = &lexical.memory_text;
        let mut writer: IndexWriter = handle
            .index
            .writer_with_num_threads(1, heap())
            .expect("writer");
        for n in 1..=COMMITS {
            writer
                .add_document(memory_doc(
                    &handle.index,
                    memory_id(n),
                    &format!("merge document {n}"),
                ))
                .expect("add");
            handle
                .commit_memory(&mut writer, LexicalCoverage::Complete(n))
                .expect("commit");
        }
        writer.wait_merging_threads().expect("merges finish");

        let retriever = TantivyLexicalRetriever::new(Arc::clone(&indexes));
        let all: Vec<u64> = (1..=COMMITS).collect();
        assert_eq!(memory_hits(&retriever, 2, "merge").expect("read"), all);
        assert_eq!(memory_hits(&retriever, 2, "13").expect("read"), [13]);
    }
}

mod token_length {
    use super::*;

    const OVER_LONG: usize = 70_000;

    fn over_long_url() -> String {
        format!("https://example.com/{}", "a".repeat(OVER_LONG))
    }

    fn over_long_word() -> String {
        "q".repeat(OVER_LONG)
    }

    /// Three memories: one holding an over-long URL, one an over-long word,
    /// and a control holding neither.
    fn corpus(raw: u8) -> (TempDir, TantivyLexicalRetriever) {
        let dir = TempDir::new().expect("tempdir");
        let indexes = registry(dir.path());
        let lexical = indexes.get(address(raw)).expect("open");
        let url_doc = format!("zebra {} lantern", over_long_url());
        let word_doc = format!("quilt {} meadow", over_long_word());
        commit_memories(
            &lexical,
            &[
                (1, url_doc.as_str()),
                (2, word_doc.as_str()),
                (3, "copper violet"),
            ],
        );
        (dir, TantivyLexicalRetriever::new(indexes))
    }

    #[test]
    fn a_memory_holding_an_over_long_token_is_reachable_by_its_other_words() {
        let (_dir, retriever) = corpus(3);
        assert_eq!(memory_hits(&retriever, 3, "zebra").expect("read"), [1]);
        assert_eq!(memory_hits(&retriever, 3, "lantern").expect("read"), [1]);
        assert_eq!(memory_hits(&retriever, 3, "quilt").expect("read"), [2]);
        assert_eq!(memory_hits(&retriever, 3, "meadow").expect("read"), [2]);
        assert_eq!(memory_hits(&retriever, 3, "copper").expect("read"), [3]);
    }

    #[test]
    fn a_memory_is_reachable_by_its_over_long_url() {
        let (_dir, retriever) = corpus(4);
        assert_eq!(
            memory_hits(&retriever, 4, &over_long_url()).expect("read"),
            [1]
        );
    }

    #[test]
    fn a_memory_is_reachable_by_its_over_long_word() {
        let (_dir, retriever) = corpus(5);
        assert_eq!(
            memory_hits(&retriever, 5, &over_long_word()).expect("read"),
            [2]
        );
    }
}

mod open_status {
    use super::*;

    /// The committed segment files of the space's memory index whose name
    /// ends in `extension`.
    fn segment_files(dir: &Path, extension: &str) -> Vec<PathBuf> {
        let mut files: Vec<PathBuf> = fs::read_dir(dir)
            .expect("read index dir")
            .map(|entry| entry.expect("entry").path())
            .filter(|path| path.extension().is_some_and(|ext| ext == extension))
            .collect();
        files.sort();
        files
    }

    fn committed_space(dirs: &TestDirs, space: SpaceAddress) -> PathBuf {
        let startup = SpaceLexical::open(dirs, space).expect("first open");
        commit_memories(&startup.lexical, &[(1, "harbor"), (2, "harbor marsh")]);
        drop(startup);
        dirs.dir(space, LexicalScope::MemoryText)
            .expect("memory dir")
    }

    #[test]
    fn an_intact_committed_index_reopens_ready_with_its_documents() {
        let dir = TempDir::new().expect("tempdir");
        let dirs = TestDirs::at(dir.path());
        let memory_dir = committed_space(&dirs, address(6));
        assert_eq!(segment_files(&memory_dir, "pos").len(), 1, "one segment");

        let again = SpaceLexical::open(&dirs, address(6)).expect("reopen");
        assert!(matches!(again.memory_status, IndexStatus::Ready));
        assert_eq!(text_hits(&again.lexical.memory_text.index, "harbor"), 2);
        assert_eq!(text_hits(&again.lexical.memory_text.index, "marsh"), 1);
    }

    #[test]
    fn a_missing_segment_file_opens_as_needing_a_rebuild() {
        let dir = TempDir::new().expect("tempdir");
        let dirs = TestDirs::at(dir.path());
        let memory_dir = committed_space(&dirs, address(7));
        let positions = segment_files(&memory_dir, "pos");
        assert_eq!(positions.len(), 1, "one committed segment");
        fs::remove_file(&positions[0]).expect("delete the positions file");
        assert!(!with_suffix(&memory_dir, TANTIVY_REBUILD_SUFFIX).exists());
        assert!(!with_suffix(&memory_dir, TANTIVY_BACKUP_SUFFIX).exists());

        let again = SpaceLexical::open(&dirs, address(7)).expect("reopen");
        assert!(
            matches!(again.memory_status, IndexStatus::NeedsRebuild { .. }),
            "an index missing a committed segment file must ask to be rebuilt, got {:?}",
            again.memory_status
        );
    }
}

mod swap_recovery {
    use super::*;

    /// A live index holding `livemarker`, Ready, and a completed `.rebuild`
    /// beside it holding `rebuildmarker`: the window after a rebuild's final
    /// commit and before its swap began.
    fn ready_live_beside_completed_rebuild(
        dirs: &TestDirs,
        space: SpaceAddress,
    ) -> (PathBuf, PathBuf) {
        let startup = SpaceLexical::open(dirs, space).expect("first open");
        commit_memories(&startup.lexical, &[(1, "livemarker")]);
        drop(startup);
        let live = dirs.dir(space, LexicalScope::MemoryText).expect("live dir");
        let rebuild = with_suffix(&live, TANTIVY_REBUILD_SUFFIX);

        fs::create_dir_all(&rebuild).expect("mkdir rebuild");
        let index = create_fresh(
            admission_at(dirs, rebuild.clone(), space, LexicalScope::MemoryText),
            memory_text_schema(),
        )
        .expect("create rebuild");
        index
            .tokenizers()
            .register(BRAIN_TOKENIZER_NAME, build_analyzer());
        let mut writer: IndexWriter = index.writer_with_num_threads(1, heap()).expect("writer");
        for n in 1..=2 {
            writer
                .add_document(memory_doc(&index, memory_id(n), "rebuildmarker"))
                .expect("add");
        }
        let mut prepared = writer.prepare_commit().expect("prepare");
        prepared.set_payload(&schema_payload_json());
        prepared.commit().expect("commit");
        drop(writer);
        drop(index);

        let check = SpaceLexical::open_existing(dirs, space)
            .expect("probe")
            .expect("live exists");
        assert!(
            matches!(check.memory_status, IndexStatus::Ready),
            "the live index is Ready before the reopen"
        );
        drop(check);
        (live, rebuild)
    }

    #[test]
    fn reopening_beside_a_completed_rebuild_leaves_no_swap_directory() {
        let dir = TempDir::new().expect("tempdir");
        let dirs = TestDirs::at(dir.path());
        let (live, rebuild) = ready_live_beside_completed_rebuild(&dirs, address(8));

        let startup = SpaceLexical::open(&dirs, address(8)).expect("reopen");
        assert!(matches!(startup.memory_status, IndexStatus::Ready));
        assert!(live.exists());
        assert!(!rebuild.exists());
        assert!(!with_suffix(&live, TANTIVY_BACKUP_SUFFIX).exists());
        let index = &startup.lexical.memory_text.index;
        assert!(
            text_hits(index, "livemarker") + text_hits(index, "rebuildmarker") > 0,
            "the surviving index holds one of the two document sets"
        );
    }

    #[test]
    fn a_completed_rebuild_beside_a_ready_live_index_is_promoted() {
        let dir = TempDir::new().expect("tempdir");
        let dirs = TestDirs::at(dir.path());
        let _ = ready_live_beside_completed_rebuild(&dirs, address(9));

        let startup = SpaceLexical::open(&dirs, address(9)).expect("reopen");
        let index = &startup.lexical.memory_text.index;
        assert_eq!(
            text_hits(index, "rebuildmarker"),
            2,
            "the completed rebuild serves reads"
        );
        assert_eq!(
            text_hits(index, "livemarker"),
            0,
            "the replaced live index no longer serves reads"
        );
    }
}

mod sealed_files {
    use super::*;
    use tantivy::directory::{Directory, FileHandle, TerminatingWrite};

    /// Plaintext bytes per sealed chunk (`sealed_file.rs` `CHUNK_LEN`, BRN-695).
    const CHUNK: usize = 64 * 1024;
    /// Key id, nonce and tag added to every sealed record.
    const OVERHEAD: usize = 4 + 12 + 16;
    /// Format marker, file id, then a sealed empty header record.
    const HEADER: usize = 2 + 16 + OVERHEAD;
    /// Plaintext length and chunk count, then a sealed empty end record.
    const EOF: usize = 16 + OVERHEAD;

    fn plaintext(len: usize) -> Vec<u8> {
        (0..len)
            .map(|i| (i.wrapping_mul(31).wrapping_add(i / CHUNK)) as u8)
            .collect()
    }

    struct Sealed {
        _dir: TempDir,
        path: PathBuf,
        directory: EncryptedDirectory,
    }

    fn directory() -> Sealed {
        let dir = TempDir::new().expect("tempdir");
        let dirs = TestDirs::at(dir.path());
        let path = dirs
            .dir(address(10), LexicalScope::MemoryText)
            .expect("memory dir");
        fs::create_dir_all(&path).expect("mkdir");
        let directory = EncryptedDirectory::open(admission_at(
            &dirs,
            path.clone(),
            address(10),
            LexicalScope::MemoryText,
        ))
        .expect("open directory");
        Sealed {
            _dir: dir,
            path,
            directory,
        }
    }

    fn write(sealed: &Sealed, name: &str, bytes: &[u8]) {
        let mut writer = sealed
            .directory
            .open_write(Path::new(name))
            .expect("open write");
        std::io::Write::write_all(&mut writer, bytes).expect("write");
        writer.terminate().expect("terminate");
    }

    fn handle(sealed: &Sealed, name: &str) -> Arc<dyn FileHandle> {
        sealed
            .directory
            .get_file_handle(Path::new(name))
            .expect("open sealed file")
    }

    fn sealed_len(plaintext_len: usize) -> usize {
        HEADER + plaintext_len.div_ceil(CHUNK) * OVERHEAD + plaintext_len + EOF
    }

    #[test]
    fn every_length_reads_back_whole_and_at_each_chunk_edge() {
        let sealed = directory();
        for len in [0, 1, CHUNK - 1, CHUNK, CHUNK + 1, 3 * CHUNK] {
            let name = format!("len-{len}.bin");
            let bytes = plaintext(len);
            write(&sealed, &name, &bytes);
            assert_eq!(
                fs::metadata(sealed.path.join(&name)).expect("stat").len() as usize,
                sealed_len(len),
                "{len}: on-disk length is header + sealed chunks + end record"
            );
            let file = handle(&sealed, &name);
            assert_eq!(file.len(), len, "{len}: plaintext length");
            assert_eq!(
                file.read_bytes(0..len).expect("whole").as_slice(),
                &bytes[..],
                "{len}: whole read"
            );
            assert!(
                file.read_bytes(0..0).expect("empty").as_slice().is_empty(),
                "{len}: 0..0"
            );
            assert!(
                file.read_bytes(len..len)
                    .expect("empty at end")
                    .as_slice()
                    .is_empty(),
                "{len}: len..len"
            );
            assert!(
                file.read_bytes(len..len + 1).is_err(),
                "{len}: a read past the end is refused"
            );
            let mut edges = vec![(0, 1.min(len))];
            let mut boundary = CHUNK;
            while boundary <= len {
                edges.push((boundary - 1, boundary));
                edges.push((boundary.saturating_sub(17), boundary));
                if boundary < len {
                    edges.push((boundary, boundary + 1));
                    edges.push((boundary - 1, boundary + 1));
                }
                boundary += CHUNK;
            }
            if len >= 3 * CHUNK {
                edges.push((CHUNK - 5, 2 * CHUNK + 5));
                edges.push((1, len - 1));
            }
            for (start, end) in edges {
                assert_eq!(
                    file.read_bytes(start..end).expect("range").as_slice(),
                    &bytes[start..end],
                    "{len}: range {start}..{end}"
                );
            }
        }
    }

    #[test]
    fn atomic_read_returns_what_atomic_write_sealed() {
        let sealed = directory();
        for len in [0, CHUNK, CHUNK + 1] {
            let name = format!("atomic-{len}.json");
            let bytes = plaintext(len);
            sealed
                .directory
                .atomic_write(Path::new(&name), &bytes)
                .expect("atomic write");
            assert_eq!(
                sealed
                    .directory
                    .atomic_read(Path::new(&name))
                    .expect("read"),
                bytes,
                "{len}"
            );
        }
    }

    /// Rewrite `name` on disk as `keep` bytes of its prefix followed by its
    /// original end record.
    fn drop_before_end_record(sealed: &Sealed, name: &str, keep: usize) {
        let path = sealed.path.join(name);
        let bytes = fs::read(&path).expect("read sealed bytes");
        let mut cut = bytes[..keep].to_vec();
        cut.extend_from_slice(&bytes[bytes.len() - EOF..]);
        fs::write(&path, cut).expect("rewrite");
    }

    #[test]
    fn a_file_missing_its_last_full_chunk_is_refused_at_open() {
        let sealed = directory();
        write(&sealed, "full.bin", &plaintext(3 * CHUNK));
        drop_before_end_record(&sealed, "full.bin", HEADER + 2 * (CHUNK + OVERHEAD));
        assert!(sealed
            .directory
            .get_file_handle(Path::new("full.bin"))
            .is_err());
    }

    #[test]
    fn a_file_missing_its_trailing_partial_chunk_is_refused_at_open() {
        let sealed = directory();
        write(&sealed, "partial.bin", &plaintext(CHUNK + 1));
        drop_before_end_record(&sealed, "partial.bin", HEADER + CHUNK + OVERHEAD);
        assert!(sealed
            .directory
            .get_file_handle(Path::new("partial.bin"))
            .is_err());
    }

    #[test]
    fn a_file_cut_inside_its_end_record_is_refused_at_open() {
        let sealed = directory();
        for len in [0, 1, CHUNK] {
            let name = format!("cut-{len}.bin");
            write(&sealed, &name, &plaintext(len));
            let path = sealed.path.join(&name);
            let bytes = fs::read(&path).expect("read sealed bytes");
            fs::write(&path, &bytes[..bytes.len() - 1]).expect("truncate");
            assert!(
                sealed.directory.get_file_handle(Path::new(&name)).is_err(),
                "{len}: a truncated end record is refused"
            );
        }
    }
}

mod query_syntax {
    use super::*;

    /// One document per syntax word, then filler that holds none of their
    /// terms. Slot `n` is document `n`.
    const DOCS: &[(u64, &str)] = &[
        (1, "alpha AND omega"),
        (2, "beta or gamma"),
        (3, "limit >5 items"),
        (4, "path /usr/ bin"),
        (5, "pair a=b here"),
        (6, "cmp x<y now"),
        (7, "zebra quilt"),
        (8, "marsh lantern"),
        (9, "copper violet"),
        (10, "harbor meadow"),
    ];

    /// Each query term and the documents that hold it literally.
    const CASES: &[(&str, u64)] = &[
        ("AND", 1),
        ("or", 2),
        (">5", 3),
        ("/usr/", 4),
        ("a=b", 5),
        ("x<y", 6),
    ];

    fn memory_corpus(raw: u8) -> (TempDir, TantivyLexicalRetriever) {
        let dir = TempDir::new().expect("tempdir");
        let indexes = registry(dir.path());
        let lexical = indexes.get(address(raw)).expect("open");
        commit_memories(&lexical, DOCS);
        (dir, TantivyLexicalRetriever::new(indexes))
    }

    fn statement_id(n: u64) -> StatementId {
        let mut bytes = [0x5a; 16];
        bytes[8..].copy_from_slice(&n.to_be_bytes());
        StatementId::from(bytes)
    }

    fn statement_corpus(raw: u8) -> (TempDir, TantivyLexicalRetriever) {
        let dir = TempDir::new().expect("tempdir");
        let indexes = registry(dir.path());
        let lexical = indexes.get(address(raw)).expect("open");
        let index = &lexical.statements.index;
        let schema = index.schema();
        let field = |name: &str| schema.get_field(name).expect(name);
        let mut writer: IndexWriter = index.writer_with_num_threads(1, heap()).expect("writer");
        for (n, text) in DOCS {
            let mut doc = TantivyDocument::default();
            doc.add_bytes(field("statement_id"), &statement_id(*n).to_bytes());
            doc.add_text(field("object_text"), text);
            doc.add_u64(field("document_kind"), 0);
            writer.add_document(doc).expect("add");
        }
        let mut prepared = writer.prepare_commit().expect("prepare");
        prepared.set_payload(&schema_payload_json());
        prepared.commit().expect("commit");
        writer.wait_merging_threads().expect("merges finish");
        lexical.statements.bump_commit_generation();
        (dir, TantivyLexicalRetriever::new(indexes))
    }

    fn statement_hits(
        retriever: &TantivyLexicalRetriever,
        raw: u8,
        term: &str,
    ) -> Result<Vec<StatementId>, LexicalError> {
        let hits = retriever.retrieve(
            NS,
            &[space_id(raw)],
            &memory_query(term),
            LexicalScope::StatementText,
            &LexicalRetrieverConfig::default(),
        )?;
        Ok(hits
            .into_iter()
            .map(|item| match item.id {
                RankedItemId::Statement(id) => id,
                other => panic!("statement scope returned {other:?}"),
            })
            .collect())
    }

    fn assert_memory_case(raw: u8, term: &str) {
        let expected = CASES
            .iter()
            .find(|(case, _)| *case == term)
            .map(|(_, slot)| *slot)
            .expect("known case");
        let (_dir, retriever) = memory_corpus(raw);
        match memory_hits(&retriever, raw, term) {
            Ok(slots) => assert_eq!(
                slots,
                [expected],
                "{term:?} matches only the document holding it"
            ),
            Err(error) => panic!("{term:?} is a literal term, not query syntax: {error}"),
        }
    }

    #[test]
    fn memory_scope_matches_and_literally() {
        assert_memory_case(11, "AND");
    }

    #[test]
    fn memory_scope_matches_lowercase_or_literally() {
        assert_memory_case(12, "or");
    }

    #[test]
    fn memory_scope_matches_a_comparison_literally() {
        assert_memory_case(13, ">5");
    }

    #[test]
    fn memory_scope_matches_a_slashed_path_literally() {
        assert_memory_case(14, "/usr/");
    }

    #[test]
    fn memory_scope_matches_an_equals_pair_literally() {
        assert_memory_case(15, "a=b");
    }

    #[test]
    fn memory_scope_matches_a_less_than_pair_literally() {
        assert_memory_case(16, "x<y");
    }

    #[test]
    fn statement_scope_matches_every_syntax_word_literally() {
        let (_dir, retriever) = statement_corpus(17);
        for (term, slot) in CASES {
            let hits = statement_hits(&retriever, 17, term)
                .unwrap_or_else(|error| panic!("{term:?} is a literal term: {error}"));
            assert_eq!(
                hits,
                [statement_id(*slot)],
                "{term:?} matches only the statement holding it"
            );
        }
    }
}
