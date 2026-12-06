//! Space plans, authenticated row addresses, scoring, caching, and read attribution compose.

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::path::Path;
    use std::sync::Arc;

    use brain_core::{SpaceId, SubjectId, VECTOR_DIM};
    use brain_index::tombstones::TombstoneBitmap;
    use brain_metadata::frame_crypto::FrameCrypto;
    use brain_metadata::tables::entity_mention::MintingFixtureKeys;
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    use brain_metadata::tables::scope::RowScope;
    use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
    use brain_metadata::tables::vector_pointer::{
        group_by_frame, FrameFetch, SealedUnder, VectorPointer, VectorPointerError,
        VECTOR_POINTER_BYTES,
    };
    use brain_ops::cache::result::{
        CacheStats, CueDigest, FilterDigest, ResultCache, ResultKey, SpaceState,
    };
    use brain_ops::handlers::encode_vector_direct::handle_encode_vector_direct;
    use brain_ops::handlers::limits::{SPACE_LIST_MAX_LIMIT, SPACE_METADATA_MAX_BYTES};
    use brain_ops::handlers::space::{handle_space_create, handle_space_delete, handle_space_list};
    use brain_ops::index::frame_reader::FrameReader;
    use brain_ops::index::read_trace::{coverage_name, strategy_name, ReadTrace, SpaceRead};
    use brain_ops::index::scan_plan::{cost, coverage, strategy, Coverage, PlanCost, Strategy};
    use brain_ops::index::space_scan::{Liveness, ScanReport};
    use brain_ops::test_support::{
        executor_sharing_stores, keyed_ops_context_for_tests, keyed_stores_for_tests,
        ops_context_for_tests, run_in_glommio, tenant_store_for,
    };
    use brain_ops::writer::wal_sink::RecordingWalSink;
    use brain_ops::{ErrorCode, OpError, RealWriterHandle};
    use brain_planner::executor::context::NamespaceStores;
    use brain_protocol::envelope::request::{
        EncodeVectorDirectRequest, MemoryKindWire, SpaceCreateRequest, SpaceDeleteRequest,
        SpaceListRequest,
    };
    use brain_storage::frames::pipeline::{open_frame, FrameAppender};
    use brain_storage::frames::segment::VectorSegment;
    use brain_storage::frames::writer::FrameKey;
    use brain_storage::frames::{score_body, Tip, FRAME_MAX_ROWS, ROW_ID_BYTES};
    use brain_storage::layout::SpacePaths;
    use redb::ReadableTableMetadata;

    const SPACE: SpaceId = SpaceId(uuid::Uuid::from_bytes([7; 16]));
    const CLASS: &str = "memory_embedding";

    struct UnusedEmbedder;

    impl brain_embed::Dispatcher for UnusedEmbedder {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            panic!("space registry operations do not embed")
        }

        fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            panic!("space registry operations do not embed")
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    fn space_create_fixture(
        directory: &Path,
        name: &str,
        stores_for: impl FnOnce(Arc<brain_metadata::MetadataDb>, &Path) -> NamespaceStores,
    ) -> (brain_ops::OpsContext, Arc<RecordingWalSink>) {
        let shard =
            Arc::new(brain_metadata::MetadataDb::open(directory.join("metadata.redb")).unwrap());
        let wtxn = shard.write_txn().unwrap();
        let namespace = brain_metadata::namespace::namespace_intern_or_get(&wtxn, "tenant", 1)
            .expect("intern namespace");
        wtxn.commit().unwrap();

        let (index, hnsw_writer) =
            brain_index::SharedHnsw::new(brain_index::IndexParams::default_v1()).unwrap();
        let stores = stores_for(shard, directory);
        let wal = Arc::new(RecordingWalSink::new());
        let writer =
            Arc::new(RealWriterHandle::new(stores.clone(), hnsw_writer).with_wal_sink(wal.clone()));
        let executor = executor_sharing_stores(Arc::new(UnusedEmbedder), index, stores, writer)
            .with_caller_namespace(namespace)
            .with_caller_space(SpaceId::derive_from_string("tenant", name))
            .with_caller_space_string(name.into());
        (ops_context_for_tests(executor, directory), wal)
    }

    #[tokio::test]
    async fn recreating_a_deleted_space_reports_state_conflict() {
        let directory = tempfile::tempdir().unwrap();
        let (ctx, wal) =
            space_create_fixture(directory.path(), "deleted-space", keyed_stores_for_tests);
        let create_request = || SpaceCreateRequest {
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
            metadata: None,
        };
        let original_request = create_request();
        let created = handle_space_create(original_request.clone(), &ctx)
            .await
            .unwrap();
        assert!(created.created);

        let deleted = handle_space_delete(
            SpaceDeleteRequest {
                request_id: *uuid::Uuid::now_v7().as_bytes(),
                act_as: None,
            },
            &ctx,
        )
        .await
        .unwrap();
        assert!(deleted.existed);
        let wal_len = wal.len();
        assert!(wal_len > 0);

        let retry_error = handle_space_create(original_request, &ctx)
            .await
            .expect_err("a cached create cannot return a deleted space");
        assert_eq!(retry_error.error_code(), ErrorCode::StateConflict);
        assert_eq!(
            retry_error.to_string(),
            "space name was deleted and cannot be re-created"
        );
        assert_eq!(wal.len(), wal_len);

        let error = handle_space_create(create_request(), &ctx)
            .await
            .expect_err("the deleted space name must be refused");
        assert_eq!(error.error_code(), ErrorCode::StateConflict);
        assert_eq!(
            error.to_string(),
            "space name was deleted and cannot be re-created"
        );
        assert_eq!(wal.len(), wal_len);
    }

    #[test]
    fn encoding_into_a_deleted_space_reports_state_conflict_without_storing_memory() {
        run_in_glommio(|| async {
            let directory = tempfile::tempdir().unwrap();
            let (mut ctx, _) =
                space_create_fixture(directory.path(), "deleted-space", keyed_stores_for_tests);
            ctx.caller_subject = Some(SubjectId::from_bytes([1; 16]));
            let created = handle_space_create(
                SpaceCreateRequest {
                    request_id: *uuid::Uuid::now_v7().as_bytes(),
                    act_as: None,
                    metadata: None,
                },
                &ctx,
            )
            .await
            .unwrap();
            assert!(created.created);

            let deleted = handle_space_delete(
                SpaceDeleteRequest {
                    request_id: *uuid::Uuid::now_v7().as_bytes(),
                    act_as: None,
                },
                &ctx,
            )
            .await
            .unwrap();
            assert!(deleted.existed);

            let tenant = tenant_store_for(&ctx, ctx.executor.caller_namespace);
            let memory_count = || {
                let rtxn = tenant.read_txn().unwrap();
                rtxn.open_table(MEMORIES_TABLE).unwrap().len().unwrap()
            };
            let before = memory_count();
            let mut vector = vec![0.0; VECTOR_DIM];
            vector[0] = 1.0;
            let error = handle_encode_vector_direct(
                EncodeVectorDirectRequest {
                    text: "write into a deleted space".into(),
                    vector,
                    model_fingerprint: [0; 16],
                    session_id: 0,
                    kind: MemoryKindWire::Episodic,
                    salience_hint: 0.5,
                    edges: vec![],
                    request_id: *uuid::Uuid::now_v7().as_bytes(),
                    txn_id: None,
                    deduplicate: false,
                    act_as: None,
                },
                &ctx,
            )
            .await
            .expect_err("writes into the deleted space must be refused");
            assert_eq!(error.error_code(), ErrorCode::StateConflict);
            assert_eq!(error.to_string(), "writer rejected: space was deleted");
            assert_eq!(memory_count(), before);
        });
    }

    #[tokio::test]
    async fn space_create_refuses_key_retirement_read_failure_before_wal_append() {
        let directory = tempfile::tempdir().unwrap();
        let (ctx, wal) = space_create_fixture(directory.path(), "no-key-source", |shard, root| {
            NamespaceStores::new(shard, root.to_path_buf())
        });
        let error = handle_space_create(
            SpaceCreateRequest {
                request_id: *uuid::Uuid::now_v7().as_bytes(),
                act_as: None,
                metadata: None,
            },
            &ctx,
        )
        .await
        .expect_err("the key retirement read must succeed before create");
        assert_eq!(error.error_code(), ErrorCode::InternalError);
        assert!(matches!(
            error,
            OpError::NamespaceStorageUnavailable { detail }
                if detail.contains("space create key retirement check")
                    && detail.contains("no key material")
        ));
        assert!(wal.is_empty());
    }

    #[tokio::test]
    async fn space_create_rejects_oversized_metadata_before_wal_append() {
        let directory = tempfile::tempdir().unwrap();
        let (ctx, wal) = space_create_fixture(
            directory.path(),
            "metadata-boundary",
            keyed_stores_for_tests,
        );
        let request = SpaceCreateRequest {
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
            metadata: Some(vec![0; SPACE_METADATA_MAX_BYTES + 1]),
        };

        let error = handle_space_create(request.clone(), &ctx)
            .await
            .expect_err("oversized metadata must be refused");
        assert_eq!(error.error_code(), ErrorCode::InvalidRequest);
        assert!(matches!(error, OpError::InvalidField { field, .. } if field == "metadata"));
        assert_eq!(wal.len(), 0);

        let accepted = handle_space_create(
            SpaceCreateRequest {
                metadata: Some(vec![0; SPACE_METADATA_MAX_BYTES]),
                ..request
            },
            &ctx,
        )
        .await
        .expect("64 KiB metadata is accepted");
        assert!(accepted.created);
        assert_eq!(wal.len(), 1);
    }

    #[tokio::test]
    async fn space_list_caps_zero_and_oversized_wire_limits() {
        let directory = tempfile::tempdir().unwrap();
        let fixture = keyed_ops_context_for_tests(Arc::new(UnusedEmbedder), directory.path());
        let wtxn = fixture.shard.write_txn().unwrap();
        let namespace =
            brain_metadata::namespace::namespace_intern_or_get(&wtxn, "tenant", 1).unwrap();
        wtxn.commit().unwrap();

        let mut ctx = fixture.ctx;
        ctx.executor = ctx.executor.with_caller_namespace(namespace);
        let tenant = tenant_store_for(&ctx, namespace);
        for rows in [
            0..SPACE_LIST_MAX_LIMIT + 1,
            SPACE_LIST_MAX_LIMIT + 1..2 * SPACE_LIST_MAX_LIMIT,
        ] {
            let wtxn = tenant.write_txn().unwrap();
            {
                let mut table = wtxn.open_table(SPACES_TABLE).unwrap();
                for row in rows {
                    let id = (row as u128).to_be_bytes();
                    let name = format!("{row:0256}");
                    let meta = SpaceMetadata::new(u64::MAX, name, None);
                    table
                        .insert(&space_key(namespace.raw(), id), &meta)
                        .unwrap();
                }
            }
            wtxn.commit().unwrap();

            for limit in [0, u32::MAX] {
                let response = handle_space_list(
                    SpaceListRequest {
                        limit,
                        act_as: None,
                    },
                    &ctx,
                )
                .await
                .unwrap();
                assert_eq!(response.spaces.len(), SPACE_LIST_MAX_LIMIT);
                let encoded = brain_protocol::ResponseBody::SpaceList(response).encode();
                assert!(encoded.len() <= brain_protocol::MAX_PAYLOAD_BYTES);
            }
        }
    }

    type Row = (u128, [f32; VECTOR_DIM]);

    #[derive(Default)]
    struct LiveRows {
        dead: BTreeSet<u128>,
    }

    impl Liveness for LiveRows {
        fn is_live(&self, row_id: u128) -> bool {
            !self.dead.contains(&row_id)
        }
    }

    struct Xorshift(u64);

    impl Xorshift {
        fn vector(&mut self) -> [f32; VECTOR_DIM] {
            let mut vector = std::array::from_fn(|_| {
                self.0 ^= self.0 << 13;
                self.0 ^= self.0 >> 7;
                self.0 ^= self.0 << 17;
                f32::from((self.0 >> 48) as u16) / 32_768.0 - 1.0
            });
            let norm = vector
                .iter()
                .map(|&lane| f64::from(lane).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(norm > 0.0);
            for lane in &mut vector {
                *lane = (f64::from(*lane) / norm) as f32;
            }
            assert!((dot(&vector, &vector) - 1.0).abs() < 1e-6);
            vector
        }
    }

    #[must_use]
    fn dot(left: &[f32; VECTOR_DIM], right: &[f32; VECTOR_DIM]) -> f64 {
        left.iter()
            .zip(right)
            .map(|(&left, &right)| f64::from(left) * f64::from(right))
            .sum()
    }

    /// Placements and memory subjects belong to the same space snapshot.
    struct SpaceFixture {
        directory: tempfile::TempDir,
        paths: SpacePaths,
        keys: MintingFixtureKeys,
        subjects: BTreeMap<u128, Option<SubjectId>>,
        placements: Vec<Vec<(u128, VectorPointer)>>,
        rows: Vec<Vec<Row>>,
        query: [f32; VECTOR_DIM],
        tip: Tip,
    }

    impl SpaceFixture {
        fn new(frames: usize, rows_per_frame: usize) -> Self {
            let mut vectors = Xorshift(0x6a09_e667_f3bc_c909);
            let directory = tempfile::tempdir().unwrap();
            let mut space = Self {
                paths: SpacePaths::at(directory.path(), SPACE),
                directory,
                keys: MintingFixtureKeys::new(),
                subjects: BTreeMap::new(),
                placements: Vec::new(),
                rows: Vec::new(),
                query: vectors.vector(),
                tip: Tip::empty(),
            };
            let mut ordinal = 1_u128;
            for frame in 0..frames {
                let frame_rows = (0..rows_per_frame)
                    .map(|_| {
                        // Distinct memories retain identical low 64 bits.
                        let row_id = (ordinal << 64) | 0xfedc_ba98_7654_3210;
                        ordinal = ordinal.checked_add(1).unwrap();
                        (row_id, vectors.vector())
                    })
                    .collect();
                let subject = if frame % 4 == 3 {
                    None
                } else {
                    Some(SubjectId::from_bytes([(frame % 4 + 1) as u8; 16]))
                };
                space.append(frame_rows, subject);
            }
            space
        }

        fn crypto(&self) -> FrameCrypto<'_> {
            FrameCrypto::new(RowScope::from_bytes(17, *SPACE.0.as_bytes()), &self.keys)
        }

        fn reader(&self) -> FrameReader<'_> {
            FrameReader::new(&self.paths, self.crypto(), CLASS)
        }

        fn append(&mut self, rows: Vec<Row>, subject: Option<SubjectId>) {
            assert!(!rows.is_empty() && rows.len() <= FRAME_MAX_ROWS);
            let sequence = u64::try_from(self.rows.len() / 3).unwrap();
            // Frames span several segments so pointer selection crosses files.
            drop(VectorSegment::open(&self.paths, SPACE, sequence).unwrap());
            let mut appender = FrameAppender::open(self.paths.clone(), SPACE, CLASS).unwrap();
            let key = FrameKey {
                space: SPACE,
                subject,
            };
            let mut placements = Vec::new();
            for &(row_id, vector) in &rows {
                placements.extend(appender.push(&self.crypto(), key, row_id, vector).unwrap());
            }
            placements.extend(appender.flush(&self.crypto()).unwrap());
            self.tip = appender.tip();
            let sealed_under = if subject.is_some() {
                SealedUnder::Subject
            } else {
                SealedUnder::Space
            };
            let pointers = placements
                .into_iter()
                .map(|placement| {
                    (
                        placement.row_id,
                        VectorPointer::new(
                            placement.segment,
                            placement.frame_offset,
                            placement.row_index,
                            sealed_under,
                        )
                        .unwrap(),
                    )
                })
                .collect();
            for &(row_id, _) in &rows {
                assert_eq!(self.subjects.insert(row_id, subject), None);
            }
            self.placements.push(pointers);
            self.rows.push(rows);
        }

        #[must_use]
        fn pointer(&self, frame: usize, row: usize) -> (u128, VectorPointer, FrameKey) {
            let (row_id, pointer) = self.placements[frame][row];
            let key = FrameKey {
                space: SPACE,
                subject: self.subjects[&row_id],
            };
            (row_id, pointer, key)
        }

        #[must_use]
        fn all_pointers(&self) -> Vec<(u128, VectorPointer, FrameKey)> {
            self.rows
                .iter()
                .enumerate()
                .flat_map(|(frame, rows)| (0..rows.len()).map(move |row| self.pointer(frame, row)))
                .collect()
        }
    }

    fn assert_scores(hits: &[(u128, f32)], rows: &[Row], query: &[f32; VECTOR_DIM]) {
        let expected: BTreeMap<_, _> = rows
            .iter()
            .map(|(row_id, vector)| (*row_id, dot(vector, query)))
            .collect();
        assert_eq!(hits.len(), expected.len());
        assert_eq!(
            hits.iter()
                .map(|&(row_id, _)| row_id)
                .collect::<BTreeSet<_>>(),
            expected.keys().copied().collect(),
        );
        for &(row_id, score) in hits {
            assert!(
                (f64::from(score) - expected[&row_id]).abs() < 2e-6,
                "row {row_id}: found {score}, expected {}",
                expected[&row_id],
            );
            assert!((-1.0..=1.0).contains(&score));
        }
        for pair in hits.windows(2) {
            assert!(pair[0].1 > pair[1].1 || (pair[0].1 == pair[1].1 && pair[0].0 < pair[1].0));
        }
    }

    #[test]
    fn a_small_space_is_planned_and_scanned_exactly() {
        let space = SpaceFixture::new(1, 40);
        assert_eq!(
            space.tip,
            Tip {
                sequence: 0,
                frames: 1,
                rows: 40,
            },
        );
        assert_eq!(coverage(space.tip, space.tip), Coverage::Covered);
        let planned = strategy(space.tip, 20_000, 10);
        assert_eq!(planned, Strategy::ExactScan { frames: 1 });
        let allowance = cost(planned, &[], space.tip);
        assert_eq!(
            allowance,
            PlanCost {
                frames_to_open: 1,
                rows_to_score: 40
            },
        );

        let (hits, report) = space
            .reader()
            .rescore(
                &LiveRows::default(),
                &space.all_pointers(),
                &space.query,
                -1.0,
                40,
            )
            .unwrap();
        assert_eq!(
            report,
            ScanReport {
                absent_segment_rows: Vec::new(),
                rows_retried_after_reclamation: 0,
                frames_opened: 1,
                frames_refused: 0,
                rows_absent: 0,
                rows_scored: 40,
                rows_dropped_dead: 0,
            },
        );
        assert_eq!(report.frames_opened, allowance.frames_to_open);
        assert_eq!(report.rows_scored, allowance.rows_to_score);
        assert_scores(&hits, &space.rows[0], &space.query);

        let (_, pointer, key) = space.pointer(0, 0);
        let segment = VectorSegment::open_read_only(&space.paths, SPACE, pointer.segment).unwrap();
        let body = open_frame(&segment, &space.crypto(), key, pointer.frame_offset, CLASS).unwrap();
        let mut body_scores = score_body(&body, &space.query).unwrap();
        body_scores.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.cmp(&right.0))
        });
        // These fixtures are unit vectors. Cosine and the storage dot product
        // agree within f32 reduction rounding, without requiring identical bits.
        for ((row_id, cosine), (stored_id, dot)) in hits.iter().zip(&body_scores) {
            assert_eq!(row_id, stored_id);
            assert!((cosine - dot).abs() < 2e-6);
        }
        let (top_ten, limited) = space
            .reader()
            .rescore(
                &LiveRows::default(),
                &space.all_pointers(),
                &space.query,
                -1.0,
                10,
            )
            .unwrap();
        assert_eq!(top_ten, hits[..10]);
        assert_eq!(limited, report);
    }

    #[test]
    fn a_large_space_rescores_only_the_shortlisted_frames() {
        let space = SpaceFixture::new(12, FRAME_MAX_ROWS);
        assert_eq!(
            space.tip,
            Tip {
                sequence: 0,
                frames: 12,
                rows: 3_072,
            },
        );
        let pointers: Vec<_> = [255, 0, 113, 7]
            .into_iter()
            .map(|row| space.pointer(7, row))
            .collect();
        let placements: Vec<_> = pointers
            .iter()
            .map(|&(id, pointer, _)| (id, pointer))
            .collect();
        let grouped = group_by_frame(&placements);
        let address = (pointers[0].1.segment, pointers[0].1.frame_offset);
        assert_eq!(
            grouped,
            vec![FrameFetch {
                segment: address.0,
                frame_offset: address.1,
                rows: [0, 7, 113, 255]
                    .into_iter()
                    .map(|row| (space.rows[7][row].0, u16::try_from(row).unwrap()))
                    .collect(),
            }],
        );
        let planned = strategy(space.tip, 2_000, 1);
        assert_eq!(planned, Strategy::CodesThenRescore { shortlist: 4 });
        assert_eq!(
            cost(planned, &grouped, space.tip),
            PlanCost {
                frames_to_open: 1,
                rows_to_score: 4,
            },
        );

        let (shortlisted, short_report) = space
            .reader()
            .rescore(&LiveRows::default(), &pointers, &space.query, -1.0, 4)
            .unwrap();
        assert_eq!(
            short_report,
            ScanReport {
                absent_segment_rows: Vec::new(),
                rows_retried_after_reclamation: 0,
                frames_opened: 1,
                frames_refused: 0,
                rows_absent: 0,
                rows_scored: 4,
                rows_dropped_dead: 0,
            },
        );
        let wanted: BTreeSet<_> = pointers.iter().map(|&(row_id, _, _)| row_id).collect();
        let shortlisted_rows: Vec<_> = space.rows[7]
            .iter()
            .filter(|(row_id, _)| wanted.contains(row_id))
            .copied()
            .collect();
        assert_scores(&shortlisted, &shortlisted_rows, &space.query);

        let exact_plan = strategy(space.tip, 20_000, 4);
        assert_eq!(exact_plan, Strategy::ExactScan { frames: 12 });
        assert_eq!(
            cost(exact_plan, &grouped, space.tip),
            PlanCost {
                frames_to_open: 12,
                rows_to_score: 3_072,
            },
        );
        let (all, exact_report) = space
            .reader()
            .rescore(
                &LiveRows::default(),
                &space.all_pointers(),
                &space.query,
                -1.0,
                3_072,
            )
            .unwrap();
        assert_eq!(
            exact_report,
            ScanReport {
                absent_segment_rows: Vec::new(),
                rows_retried_after_reclamation: 0,
                frames_opened: 12,
                frames_refused: 0,
                rows_absent: 0,
                rows_scored: 3_072,
                rows_dropped_dead: 0,
            },
        );
        assert!(short_report.frames_opened < exact_report.frames_opened);
        assert!(short_report.rows_scored < exact_report.rows_scored);
        assert_eq!(all.len(), 3_072);
        let exact_shortlist: Vec<_> = all
            .into_iter()
            .filter(|(row_id, _)| wanted.contains(row_id))
            .collect();
        assert_eq!(shortlisted, exact_shortlist);
    }

    #[test]
    fn a_pointer_round_trips_to_the_row_it_names() {
        let space = SpaceFixture::new(4, FRAME_MAX_ROWS);
        assert_eq!(ROW_ID_BYTES, 16);
        assert_eq!(VECTOR_POINTER_BYTES, 19);
        let originals = [
            space.pointer(3, 255),
            space.pointer(0, 1),
            space.pointer(1, 113),
            space.pointer(0, 0),
            space.pointer(3, 0),
        ];
        assert_ne!(originals[1].0, originals[3].0);
        assert_eq!(originals[1].0 as u64, originals[3].0 as u64);
        let parsed: Vec<_> = originals
            .iter()
            .map(|&(row_id, pointer, key)| {
                let bytes = pointer.to_bytes();
                assert_eq!(bytes.len(), VECTOR_POINTER_BYTES);
                let decoded = VectorPointer::from_bytes(bytes).unwrap();
                assert_eq!(decoded, pointer);
                (row_id, decoded, key)
            })
            .collect();
        let placements: Vec<_> = parsed
            .iter()
            .map(|&(id, pointer, _)| (id, pointer))
            .collect();
        let grouped = group_by_frame(&placements);
        assert_eq!(grouped.len(), 3);
        let (hits, report) = space
            .reader()
            .rescore(
                &LiveRows::default(),
                &parsed,
                &space.query,
                -1.0,
                parsed.len(),
            )
            .unwrap();
        let selected_rows: Vec<_> = [(3, 255), (0, 1), (1, 113), (0, 0), (3, 0)]
            .into_iter()
            .map(|(frame, row)| space.rows[frame][row])
            .collect();
        assert_scores(&hits, &selected_rows, &space.query);
        assert_eq!(report.frames_opened, 3);
        assert_eq!(report.frames_refused, 0);
        assert_eq!(report.rows_scored, 5);

        let mut invalid_tag = originals[0].1.to_bytes();
        invalid_tag[18] = 2;
        assert_eq!(
            VectorPointer::from_bytes(invalid_tag),
            Err(VectorPointerError::InvalidSealedUnder { tag: 2 }),
        );
        let index = u16::try_from(FRAME_MAX_ROWS).unwrap();
        let mut invalid_row = originals[0].1.to_bytes();
        invalid_row[16..18].copy_from_slice(&index.to_be_bytes());
        assert_eq!(
            VectorPointer::from_bytes(invalid_row),
            Err(VectorPointerError::RowIndexOutOfBounds {
                index,
                bound: FRAME_MAX_ROWS,
            }),
        );

        let short_space = SpaceFixture::new(1, 2);
        let (_, first, key) = short_space.pointer(0, 0);
        let absent =
            VectorPointer::new(first.segment, first.frame_offset, 2, first.sealed_under).unwrap();
        // A pointer naming a row its frame does not hold is skipped and counted:
        // one stale pointer must not fail the whole space's scan. The memory is
        // simply absent from the answer.
        let (hits, report) = short_space
            .reader()
            .rescore(
                &LiveRows::default(),
                &[(17, absent, key)],
                &short_space.query,
                -1.0,
                1,
            )
            .expect("an absent frame row is skipped, not an error");
        assert!(hits.is_empty(), "the absent row cannot score: {hits:?}");
        assert_eq!(report.rows_absent, 1);
        assert_eq!(report.rows_scored, 0);
    }

    #[test]
    fn a_tip_that_advanced_invalidates_a_cached_answer() {
        let mut space = SpaceFixture::new(1, 4);
        let space_bytes = *SPACE.0.as_bytes();
        let key = ResultKey::new(
            CueDigest([1; 32]),
            9,
            vec![space_bytes],
            10,
            FilterDigest([2; 32]),
        );
        let mut cache = ResultCache::with_capacity(2);
        let (hits, _) = space
            .reader()
            .rescore(
                &LiveRows::default(),
                &space.all_pointers(),
                &space.query,
                -1.0,
                10,
            )
            .unwrap();
        let ids: Vec<_> = hits.into_iter().map(|(row_id, _)| row_id).collect();
        let old_tip = space.tip;
        let mut state = SpaceState::new(old_tip, TombstoneBitmap::new());
        cache.put(key.clone(), vec![(space_bytes, &state)], ids.clone());
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get(&key, &[(space_bytes, &state)]), Some(ids));

        space.append(
            vec![(u128::MAX, space.query)],
            Some(SubjectId::from_bytes([1; 16])),
        );
        state.set_tip(space.tip);
        assert_eq!(
            space.tip,
            Tip {
                sequence: 0,
                frames: 2,
                rows: 5
            }
        );
        assert_eq!(
            coverage(space.tip, old_tip),
            Coverage::Behind {
                tail_frames: 1,
                tail_rows: 1,
            },
        );
        assert_eq!(cache.get(&key, &[(space_bytes, &state)]), None);
        assert_eq!(cache.len(), 0);
        assert_eq!(
            cache.stats(),
            CacheStats {
                hits: 1,
                misses: 1,
                stale: 1,
                evictions: 0,
                rejected: 0,
            },
        );
        state.set_tip(old_tip);
        assert_eq!(cache.get(&key, &[(space_bytes, &state)]), None);
        assert_eq!(cache.stats().stale, 1);
        state.set_tip(space.tip);

        let (fresh, report) = space
            .reader()
            .rescore(
                &LiveRows::default(),
                &space.all_pointers(),
                &space.query,
                -1.0,
                10,
            )
            .unwrap();
        assert_eq!(report.frames_opened, 2);
        let fresh_ids: Vec<_> = fresh.into_iter().map(|(row_id, _)| row_id).collect();
        assert_eq!(fresh_ids.len(), 5);
        assert_eq!(fresh_ids[0], u128::MAX);
        cache.put(key.clone(), vec![(space_bytes, &state)], fresh_ids.clone());
        assert_eq!(cache.get(&key, &[(space_bytes, &state)]), Some(fresh_ids));
        assert_eq!(cache.len(), 1);
        assert_eq!(
            cache.stats(),
            CacheStats {
                hits: 2,
                misses: 2,
                stale: 1,
                evictions: 0,
                rejected: 0,
            },
        );
    }

    #[test]
    fn a_read_trace_attributes_the_stages_it_was_given() {
        let space = SpaceFixture::new(1, 40);
        let liveness = LiveRows {
            dead: [space.rows[0][3].0, space.rows[0][17].0]
                .into_iter()
                .collect(),
        };
        let (hits, report) = space
            .reader()
            .rescore(&liveness, &space.all_pointers(), &space.query, -1.0, 40)
            .unwrap();
        assert_eq!(
            report,
            ScanReport {
                absent_segment_rows: Vec::new(),
                rows_retried_after_reclamation: 0,
                frames_opened: 1,
                frames_refused: 0,
                rows_absent: 0,
                rows_scored: 40,
                rows_dropped_dead: 2,
            },
        );
        assert_eq!(hits.len(), 38);
        let live_rows: Vec<_> = space.rows[0]
            .iter()
            .filter(|(row_id, _)| !liveness.dead.contains(row_id))
            .copied()
            .collect();
        assert_scores(&hits, &live_rows, &space.query);
        let covered = coverage(space.tip, space.tip);
        let planned = strategy(space.tip, 20_000, 10);
        assert_eq!(covered, Coverage::Covered);
        assert_eq!(planned, Strategy::ExactScan { frames: 1 });

        // Stage shares reflect the supplied timings and account for all elapsed time.
        for (embed_micros, scan_micros, expected) in [
            (900, 80, (9_000_u32, 800_u32, 200_u32)),
            (80, 900, (800_u32, 9_000_u32, 200_u32)),
        ] {
            let read = SpaceRead {
                space: [7; 16],
                tip: space.tip,
                coverage: coverage_name(&covered),
                strategy: strategy_name(planned),
                frames_opened: report.frames_opened,
                rows_scored: report.rows_scored,
                rows_dropped_dead: report.rows_dropped_dead,
                hits: u64::try_from(hits.len()).unwrap(),
                micros: scan_micros,
            };
            assert_eq!(read.coverage, "covered");
            assert_eq!(read.strategy, "rescore");
            let mut trace = ReadTrace::cold(embed_micros);
            trace.record_space(read.clone());
            trace.fused = u64::try_from(hits.len()).unwrap();
            trace.returned = 10;
            trace.total_micros = 1_000;
            assert_eq!(trace.spaces, vec![read]);
            assert_eq!(trace.totals(), (1, 40));
            let shares = trace.shares().expect("the stage timers do not overlap");
            assert_eq!((shares.embed(), shares.scan(), shares.other()), expected);
            assert_eq!(
                shares
                    .embed()
                    .saturating_add(shares.scan())
                    .saturating_add(shares.other()),
                10_000,
            );
            if embed_micros == 900 {
                assert!(trace
                    .summary()
                    .starts_with("embed=900us(90.00%) scan=80us(8.00%)"));
            } else {
                assert!(trace
                    .summary()
                    .starts_with("scan=900us(90.00%) embed=80us(8.00%)"));
            }
            let serialized = serde_json::to_value(&trace).unwrap();
            assert_eq!(serialized["spaces"][0]["coverage"], "covered");
            assert_eq!(serialized["spaces"][0]["strategy"], "rescore");
            assert_eq!(serialized["spaces"][0]["rows_dropped_dead"], 2);
            assert_eq!(serialized["spaces"][0]["hits"], 38);
        }
        assert_eq!(coverage_name(&coverage(space.tip, Tip::empty())), "behind");
        assert_eq!(
            strategy_name(strategy(space.tip, 0, 10)),
            "codes_then_rescore",
        );
    }

    #[test]
    fn a_refused_subject_frame_is_counted_while_other_rows_still_score() {
        let space = SpaceFixture::new(4, 4);
        let pointers = space.all_pointers();
        let reader = space.reader();
        let (_, before) = reader
            .rescore(&LiveRows::default(), &pointers, &space.query, -1.0, 16)
            .unwrap();
        assert_eq!(before.frames_opened, 4);
        assert_eq!(before.frames_refused, 0);
        assert_eq!(before.rows_scored, 16);

        let subject = space.subjects[&space.rows[1][0].0].unwrap();
        assert!(space.keys.destroy_subject(subject));
        let (hits, report) = reader
            .rescore(&LiveRows::default(), &pointers, &space.query, -1.0, 16)
            .unwrap();
        assert_eq!(
            report,
            ScanReport {
                absent_segment_rows: Vec::new(),
                rows_retried_after_reclamation: 0,
                frames_opened: 3,
                frames_refused: 1,
                rows_absent: 0,
                rows_scored: 12,
                rows_dropped_dead: 0,
            },
        );
        let surviving_rows: Vec<_> = space
            .rows
            .iter()
            .flatten()
            .filter(|(row_id, _)| space.subjects[row_id] != Some(subject))
            .copied()
            .collect();
        assert_scores(&hits, &surviving_rows, &space.query);
    }

    #[test]
    fn an_empty_space_answers_without_opening_a_frame() {
        let space = SpaceFixture::new(0, 0);
        assert_eq!(space.tip, Tip::empty());
        assert_eq!(coverage(space.tip, Tip::empty()), Coverage::Empty);
        assert_eq!(
            coverage(
                space.tip,
                Tip {
                    sequence: 0,
                    frames: 9,
                    rows: 99,
                }
            ),
            Coverage::Empty,
        );
        let planned = strategy(space.tip, 20_000, 10);
        assert_eq!(planned, Strategy::ExactScan { frames: 0 });
        assert_eq!(
            cost(planned, &[], space.tip),
            PlanCost {
                frames_to_open: 0,
                rows_to_score: 0,
            },
        );
        let (hits, report) = space
            .reader()
            .rescore(
                &LiveRows::default(),
                &space.all_pointers(),
                &space.query,
                -1.0,
                10,
            )
            .unwrap();
        assert_eq!(hits, Vec::<(u128, f32)>::new());
        assert_eq!(
            report,
            ScanReport {
                absent_segment_rows: Vec::new(),
                rows_retried_after_reclamation: 0,
                frames_opened: 0,
                frames_refused: 0,
                rows_absent: 0,
                rows_scored: 0,
                rows_dropped_dead: 0,
            },
        );
        assert!(space.all_pointers().is_empty());
        assert!(!space.paths.root().exists());
        assert_eq!(
            std::fs::read_dir(space.directory.path()).unwrap().count(),
            0,
        );
        assert_eq!(coverage_name(&Coverage::Empty), "empty");
    }
}
