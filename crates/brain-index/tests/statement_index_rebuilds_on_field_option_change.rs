//! A statement index filed under a schema that differs from the current one
//! only in a field's options opens as needing a rebuild, never as ready: the
//! fields keep their names and types, but what each one stores (here, a
//! fast column per document) is part of the index's format, and an index is
//! read only under the exact schema that wrote it.

use std::fs;

use ::brain_index;
use brain_core::{NamespaceId, SpaceId};
use brain_index::tantivy_shard::create_fresh;
use brain_index::{
    schema_payload_json, statements_schema, IndexStatus, LexicalDirs, LexicalScope, SpaceAddress,
    SpaceLexical, TantivyRebuildReason,
};
use tantivy::schema::{FieldEntry, FieldType, Schema};
use tantivy::TantivyDocument;
use tempfile::TempDir;

#[path = "support/lexical.rs"]
mod support;

use support::TestDirs;

fn space() -> SpaceAddress {
    SpaceAddress::new(NamespaceId::SYSTEM, SpaceId::from([4; 16]))
}

/// The current statement schema with a fast column added to each bytes
/// field that names a statement's source memory.
fn with_fast_source_columns() -> Schema {
    let mut builder = Schema::builder();
    for (_, entry) in statements_schema().fields() {
        let entry = match entry.field_type() {
            FieldType::Bytes(options)
                if !options.is_fast() && entry.name().ends_with("_source") =>
            {
                FieldEntry::new_bytes(entry.name().to_owned(), options.clone().set_fast())
            }
            _ => entry.clone(),
        };
        builder.add_field(entry);
    }
    builder.build()
}

#[test]
fn a_statement_index_whose_schema_differs_only_in_field_options_opens_as_needing_a_rebuild() {
    let dir = TempDir::new().expect("tempdir");
    let dirs = TestDirs::at(dir.path());
    let older = with_fast_source_columns();
    assert_ne!(older, statements_schema());
    assert_eq!(
        older
            .fields()
            .map(|(_, entry)| entry.name().to_owned())
            .collect::<Vec<_>>(),
        statements_schema()
            .fields()
            .map(|(_, entry)| entry.name().to_owned())
            .collect::<Vec<_>>()
    );

    let path = dirs
        .dir(space(), LexicalScope::StatementText)
        .expect("statement directory");
    fs::create_dir_all(&path).expect("create directory");
    let identity = dirs
        .generation(space())
        .expect("generation")
        .expect("fixture generation");
    let admission = dirs
        .admit(space(), identity, LexicalScope::StatementText)
        .expect("admission");
    let index = create_fresh(admission, older).expect("create index");
    let mut writer = index
        .writer_with_num_threads::<TantivyDocument>(
            1,
            usize::try_from(brain_core::bounds::MIN_TEXT_WRITER_HEAP_BYTES).expect("heap"),
        )
        .expect("writer");
    let mut commit = writer.prepare_commit().expect("prepare");
    commit.set_payload(&schema_payload_json());
    commit.commit().expect("commit");
    drop(writer);
    drop(index);

    let startup = SpaceLexical::open(&dirs, space()).expect("open");
    assert!(
        matches!(
            startup.statements_status,
            IndexStatus::NeedsRebuild {
                reason: TantivyRebuildReason::SchemaMismatch
            }
        ),
        "{:?}",
        startup.statements_status
    );
    assert_eq!(
        startup.lexical.statements.index.schema(),
        statements_schema()
    );
}
