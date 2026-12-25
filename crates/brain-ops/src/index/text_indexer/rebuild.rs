//! Rebuilds a quiesced lexical scope from its owning generation's records.

use std::fs::{self, File};
use std::io;
#[cfg(unix)]
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use brain_index::tantivy_shard::{create_fresh, EncryptedDirectory, LexicalCoverage};
use brain_index::{
    build_analyzer, memory_text_schema, statements_schema, IndexStatus, LexicalDirs,
    LexicalGenerationIdentity, LexicalOpenError, LexicalScope, SpaceAddress, SpaceLexical,
    WriterPermit, WriterPermits, BRAIN_TOKENIZER_NAME, TANTIVY_BACKUP_SUFFIX,
};
use brain_metadata::tables::memory::{decode_memory_row, RAW_MEMORIES_TABLE};
use brain_metadata::tables::next_lsn::NEXT_LSN_TABLE;
use brain_metadata::{GenerationReadKeys, RowScope, TextReader};
use redb::{ReadTransaction, ReadableTable};
use tantivy::{Directory, Index, IndexWriter, TantivyError};
use thiserror::Error;

use super::memory::{IndexerError, MemoryDocument, MemoryDocumentFields, ReindexError};
use super::statement::{self, StatementFields, StatementPublicationError};

const COMMIT_CHUNK: usize = 1024;

/// The owning shard repairs this exact generation and acknowledges its committed memory frontier.
#[cfg(target_os = "linux")]
pub struct MemoryRepairRequest {
    space: SpaceAddress,
    identity: LexicalGenerationIdentity,
    reply: flume::Sender<MemoryRepairAck>,
}

#[cfg(target_os = "linux")]
impl MemoryRepairRequest {
    pub fn new(
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
    ) -> (Self, flume::Receiver<MemoryRepairAck>) {
        let (reply, ack) = flume::bounded(1);
        (
            Self {
                space,
                identity,
                reply,
            },
            ack,
        )
    }

    pub fn space(&self) -> SpaceAddress {
        self.space
    }

    pub fn identity(&self) -> LexicalGenerationIdentity {
        self.identity
    }

    pub fn acknowledge(self, ack: MemoryRepairAck) {
        let _ = self.reply.try_send(ack);
    }
}

#[cfg(target_os = "linux")]
pub enum MemoryRepairAck {
    Committed(u64),
    Obsolete,
    Retry,
}

#[derive(Debug, Clone)]
pub struct RebuildReport {
    pub scope: LexicalScope,
    pub rows_processed: u64,
    pub duration: Duration,
}

#[derive(Debug, Error)]
pub enum RebuildError {
    #[error("the shard lexical writer pool has no free permit after {waited:?}")]
    WriterUnavailable { waited: Duration },
    #[error("io: {0}")]
    Io(#[from] io::Error),
    #[error("tantivy: {0}")]
    Tantivy(#[from] TantivyError),
    #[error("metadata: {0}")]
    Metadata(String),
    #[error(transparent)]
    StoredRow(#[from] brain_metadata::tables::StoredRowDecodeError),
    #[error("lexical directory: {0}")]
    Directory(#[from] LexicalOpenError),
    #[error("the pinned records no longer own the lexical directory")]
    WrongGeneration,
    #[cfg(target_os = "linux")]
    #[error("could not read the generation owner stamp: {0}")]
    OwnerStamp(#[source] Box<dyn std::error::Error + Send + Sync>),
    #[error("lexical swap candidate still occupies {0}")]
    UnresolvedSwap(PathBuf),
    #[error("the published rebuild is incomplete")]
    Incomplete,
    #[error("active memory {0:?} has no text in the rebuild snapshot")]
    MissingMemoryText(brain_core::MemoryId),
    #[error(transparent)]
    StatementProjection(#[from] StatementPublicationError),
    #[error(transparent)]
    MemoryProjection(#[from] ReindexError),
    #[error(transparent)]
    MemorySchema(#[from] IndexerError),
}

/// One snapshot from the verified records owner, with that owner's read keys.
pub struct RebuildSnapshot<'a> {
    identity: LexicalGenerationIdentity,
    scope: RowScope,
    txn: &'a ReadTransaction,
    keys: &'a GenerationReadKeys,
}

impl<'a> RebuildSnapshot<'a> {
    pub fn new(
        identity: brain_storage::SpaceIdentity,
        scope: RowScope,
        txn: &'a ReadTransaction,
        keys: &'a GenerationReadKeys,
    ) -> Result<Self, RebuildError> {
        if identity != keys.identity() || identity.space() != scope.space() {
            return Err(RebuildError::WrongGeneration);
        }
        #[cfg(target_os = "linux")]
        require_records_owner(txn, keys)?;
        let identity = LexicalGenerationIdentity::new(
            *identity.namespace().as_bytes(),
            *identity.space().0.as_bytes(),
            *identity.generation().as_bytes(),
        )
        .map_err(|_| RebuildError::WrongGeneration)?;
        Ok(Self {
            identity,
            scope,
            txn,
            keys,
        })
    }

    fn address(&self) -> SpaceAddress {
        SpaceAddress::new(self.scope.namespace(), self.scope.space())
    }

    fn coverage(&self, indexed_rows: u64) -> Result<LexicalCoverage, RebuildError> {
        // The generation writer advances NEXT_LSN in the transaction that applies its records.
        let table = self
            .txn
            .open_table(NEXT_LSN_TABLE)
            .map_err(ReindexError::from)?;
        let next = table
            .get(())
            .map_err(ReindexError::from)?
            .map(|entry| entry.value());
        Ok(match next {
            Some(next) if next > 0 => LexicalCoverage::Complete(next - 1),
            None if indexed_rows == 0 => LexicalCoverage::Complete(0),
            _ => LexicalCoverage::Unavailable,
        })
    }
}

#[cfg(target_os = "linux")]
fn require_records_owner(
    txn: &ReadTransaction,
    keys: &GenerationReadKeys,
) -> Result<(), RebuildError> {
    let owners = txn
        .open_table(brain_metadata::db::SPACE_RECORDS_OWNER_TABLE)
        .map_err(|error| RebuildError::OwnerStamp(Box::new(error)))?;
    let owner = owners
        .get("generation")
        .map_err(|error| RebuildError::OwnerStamp(Box::new(error)))?
        .ok_or(RebuildError::WrongGeneration)?;
    let (fields, remainder) = owner.value().as_chunks::<16>();
    let ([namespace, space, generation, binding], []) = (fields, remainder) else {
        return Err(RebuildError::WrongGeneration);
    };
    let identity = keys.identity();
    if namespace != identity.namespace().as_bytes()
        || space != identity.space().0.as_bytes()
        || generation != identity.generation().as_bytes()
        || binding != keys.binding().as_bytes()
    {
        return Err(RebuildError::WrongGeneration);
    }
    Ok(())
}

/// Rebuild the memory text of one admitted generation.
///
/// The rebuild asks idle holders to return a writer and waits up to the
/// writer pool's release bound (one commit interval). If no writer becomes
/// available, it returns [`RebuildError::WriterUnavailable`] and leaves the
/// index untouched.
pub fn rebuild_memory_text(
    dirs: &dyn LexicalDirs,
    writers: &WriterPermits,
    source: &RebuildSnapshot<'_>,
) -> Result<RebuildReport, RebuildError> {
    rebuild_with(
        dirs,
        writers,
        source,
        memory_text_schema(),
        LexicalScope::MemoryText,
        |writer, index| {
            let rows = iterate_memories(writer, index, source)?;
            Ok((
                rows,
                source
                    .coverage(rows)?
                    .payload(source.identity, LexicalScope::MemoryText),
            ))
        },
    )
}

fn iterate_memories(
    writer: &mut IndexWriter,
    index: &Index,
    source: &RebuildSnapshot<'_>,
) -> Result<u64, RebuildError> {
    let fields = MemoryDocumentFields::resolve(index)?;
    let rtxn = source.txn;
    let memories = rtxn
        .open_table(RAW_MEMORIES_TABLE)
        .map_err(|e| RebuildError::Metadata(format!("open MEMORIES_TABLE: {e}")))?;
    let texts =
        TextReader::open(rtxn, Some(source.keys), source.scope).map_err(ReindexError::from)?;
    let mut count: u64 = 0;
    let mut chunk: usize = 0;
    for entry in memories
        .iter()
        .map_err(|e| RebuildError::Metadata(format!("memories iter: {e}")))?
    {
        let (key, value) = entry.map_err(|e| RebuildError::Metadata(format!("row read: {e}")))?;
        let key_bytes = key.value();
        let meta = decode_memory_row(key_bytes, value.value())?;
        if !meta.is_active() || !source.scope.owns(meta.namespace_id, meta.space_id_bytes) {
            continue;
        }
        if meta.memory_id().to_be_bytes() != key_bytes {
            return Err(ReindexError::MemoryScope.into());
        }
        let Some(memory) = MemoryDocument::from_records(
            source.keys.identity(),
            rtxn,
            &texts,
            Some(source.keys),
            Some(source.keys),
            &meta,
        )?
        else {
            return Err(RebuildError::MissingMemoryText(meta.memory_id()));
        };
        writer.add_document(fields.document(&memory))?;

        count += 1;
        chunk += 1;
        if chunk >= COMMIT_CHUNK {
            writer.commit()?;
            chunk = 0;
        }
    }

    Ok(count)
}

/// Rebuild canonical fact and derived document text of one admitted generation.
///
/// The rebuild asks idle holders to return a writer and waits up to the
/// writer pool's release bound (one commit interval). If no writer becomes
/// available, it returns [`RebuildError::WriterUnavailable`] and leaves the
/// index untouched.
pub fn rebuild_statements(
    dirs: &dyn LexicalDirs,
    writers: &WriterPermits,
    source: &RebuildSnapshot<'_>,
) -> Result<RebuildReport, RebuildError> {
    rebuild_with(
        dirs,
        writers,
        source,
        statements_schema(),
        LexicalScope::StatementText,
        |writer, index| {
            let fields = StatementFields::for_index(index, source.identity)
                .map_err(|error| RebuildError::Metadata(error.to_string()))?;
            let mut rows = 0_u64;
            statement::visit_statement_documents(
                source.txn,
                source.keys.identity(),
                source.scope,
                source.keys,
                |op| {
                    statement::apply_op(writer, &fields, &op)
                        .map_err(StatementPublicationError::Write)?;
                    rows += 1;
                    if rows.is_multiple_of(COMMIT_CHUNK as u64) {
                        writer.commit().map_err(StatementPublicationError::Write)?;
                    }
                    Ok(())
                },
            )?;
            Ok((
                rows,
                source
                    .coverage(rows)?
                    .payload(source.identity, LexicalScope::StatementText),
            ))
        },
    )
}

/// A writer permit for a rebuild. Holders of idle writers give one back
/// within the pool's release bound; past it every writer is busy and the
/// rebuild is refused with how long it waited.
fn acquire_writer_permit(writers: &WriterPermits) -> Result<WriterPermit, RebuildError> {
    let started = Instant::now();
    writers
        .acquire_blocking()
        .ok_or_else(|| RebuildError::WriterUnavailable {
            waited: started.elapsed(),
        })
}

fn rebuild_with(
    dirs: &dyn LexicalDirs,
    writers: &WriterPermits,
    source: &RebuildSnapshot<'_>,
    schema: tantivy::schema::Schema,
    scope: LexicalScope,
    populate: impl FnOnce(&mut IndexWriter, &Index) -> Result<(u64, String), RebuildError>,
) -> Result<RebuildReport, RebuildError> {
    let started = Instant::now();
    // The rebuild holds a shard permit for as long as its writer lives.
    let permit = acquire_writer_permit(writers)?;
    let space = source.address();
    let identity = source.identity;
    drop(SpaceLexical::open_generation(dirs, space, identity)?);
    let live = dirs.admit(space, identity, scope)?;
    let staged = live.rebuild();
    let backup = path_with_suffix(live.path(), TANTIVY_BACKUP_SUFFIX);
    require_absent(staged.path())?;
    require_absent(&backup)?;

    fs::create_dir(staged.path())?;
    let index = create_fresh(staged.clone(), schema)?;
    index
        .tokenizers()
        .register(BRAIN_TOKENIZER_NAME, build_analyzer());
    let mut writer = index.writer_with_num_threads(1, super::writer_heap::bytes())?;
    writer.set_merge_policy(super::merge_policy::policy());
    let (rows, payload) = populate(&mut writer, &index)?;
    let mut prepared = writer.prepare_commit()?;
    prepared.set_payload(&payload);
    prepared.commit()?;
    writer.wait_merging_threads()?;
    drop(permit);
    index.directory().sync_directory()?;
    drop(index);

    #[cfg(unix)]
    let committed_dir = fs::metadata(staged.path())?;
    let replacement = Index::open(EncryptedDirectory::open(staged.clone())?)?;
    let reader = replacement.reader()?;
    reader.reload()?;
    drop(reader);
    drop(replacement);

    let current = dirs.admit(space, identity, scope)?;
    if current.path() != live.path() {
        return Err(RebuildError::WrongGeneration);
    }
    let parent = File::open(live.path().parent().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            "lexical directory has no parent",
        )
    })?)?;
    fs::rename(live.path(), &backup)?;
    parent.sync_all()?;
    fs::rename(staged.path(), live.path())?;
    parent.sync_all()?;

    let reopened = SpaceLexical::open_generation(dirs, space, identity)?;
    #[cfg(unix)]
    {
        let published_dir = fs::metadata(live.path())?;
        if (committed_dir.dev(), committed_dir.ino()) != (published_dir.dev(), published_dir.ino())
        {
            return Err(RebuildError::Incomplete);
        }
    }
    let status = match scope {
        LexicalScope::MemoryText => reopened.memory_status,
        LexicalScope::StatementText => reopened.statements_status,
    };
    if !matches!(status, IndexStatus::Ready) {
        return Err(RebuildError::Incomplete);
    }
    Ok(RebuildReport {
        scope,
        rows_processed: rows,
        duration: started.elapsed(),
    })
}

fn require_absent(path: &Path) -> Result<(), RebuildError> {
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
        Ok(_) => Err(RebuildError::UnresolvedSwap(path.to_path_buf())),
    }
}

fn path_with_suffix(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    name.into()
}

#[cfg(test)]
mod tests;
