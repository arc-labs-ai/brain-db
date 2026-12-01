//! Space plans, authenticated row addresses, scoring, caching, and read attribution compose.

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::{BTreeMap, BTreeSet};

    use brain_core::{SpaceId, VECTOR_DIM};
    use brain_index::tombstones::TombstoneBitmap;
    use brain_metadata::tables::vector_pointer::{
        group_by_frame, FrameFetch, SealedUnder, VectorPointer, VectorPointerError,
        VECTOR_POINTER_BYTES,
    };
    use brain_ops::cache::result::{
        CacheStats, CueDigest, FilterDigest, ResultCache, ResultKey, SpaceState,
    };
    use brain_ops::index::read_trace::{coverage_name, strategy_name, ReadTrace, SpaceRead};
    use brain_ops::index::scan_plan::{cost, coverage, strategy, Coverage, PlanCost, Strategy};
    use brain_ops::index::space_scan::{
        exact_scan, rescore, FrameSource, Liveness, ScanError, ScanReport,
    };
    use brain_storage::frames::{
        append_frame, body_bytes, encode_body, read_frame, row_ids, score_body, FrameError, Tip,
        FRAME_MAX_ROWS, FRAME_NONCE_BYTES, ROW_ID_BYTES,
    };

    type Row = (u128, [f32; VECTOR_DIM]);

    #[derive(Debug, thiserror::Error)]
    enum SourceError {
        #[error("segment {segment} is absent from the space snapshot")]
        MissingSegment { segment: u64 },
        #[error("frame offset {frame_offset} exceeds the platform address range")]
        OffsetOutsideAddressRange { frame_offset: u64 },
        #[error(transparent)]
        Frame(#[from] FrameError),
    }

    /// An identity-sealed snapshot; shared reads record opens on one test thread.
    #[derive(Default)]
    struct MemoryFrames {
        segments: BTreeMap<u64, Vec<u8>>,
        append_order: Vec<(u64, u64)>,
        opened: RefCell<Vec<(u64, u64)>>,
    }

    impl MemoryFrames {
        fn append(&mut self, segment: u64, rows: &[Row]) -> (u64, u64) {
            let body = encode_body(rows).unwrap();
            assert_eq!(body.len(), body_bytes(rows.len()));
            let bytes = self.segments.entry(segment).or_default();
            let frame_offset = u64::try_from(bytes.len()).unwrap();
            append_frame(bytes, &[0; FRAME_NONCE_BYTES], &body).unwrap();
            let address = (segment, frame_offset);
            self.append_order.push(address);
            address
        }

        #[must_use]
        fn opened(&self) -> Vec<(u64, u64)> {
            self.opened.borrow().clone()
        }

        fn clear_opened(&mut self) {
            self.opened.get_mut().clear();
        }
    }

    impl FrameSource for MemoryFrames {
        type Error = SourceError;

        fn open_frame(&self, segment: u64, frame_offset: u64) -> Result<Vec<u8>, Self::Error> {
            self.opened.borrow_mut().push((segment, frame_offset));
            let bytes = self
                .segments
                .get(&segment)
                .ok_or(SourceError::MissingSegment { segment })?;
            let offset = usize::try_from(frame_offset)
                .map_err(|_| SourceError::OffsetOutsideAddressRange { frame_offset })?;
            Ok(read_frame(bytes, offset)?.sealed.to_vec())
        }

        fn frames(&self) -> Result<Vec<(u64, u64)>, Self::Error> {
            Ok(self.append_order.clone())
        }
    }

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

    struct SpaceFixture {
        source: MemoryFrames,
        rows: Vec<Vec<Row>>,
        query: [f32; VECTOR_DIM],
        tip: Tip,
    }

    impl SpaceFixture {
        fn new(frames: usize, rows_per_frame: usize) -> Self {
            let mut vectors = Xorshift(0x6a09_e667_f3bc_c909);
            let query = vectors.vector();
            let mut source = MemoryFrames::default();
            let mut rows = Vec::new();
            let mut tip = Tip::empty();
            let mut ordinal = 1_u128;
            for frame in 0..frames {
                let frame_rows: Vec<_> = (0..rows_per_frame)
                    .map(|_| {
                        // Distinct memories retain identical low 64 bits.
                        let row_id = (ordinal << 64) | 0xfedc_ba98_7654_3210;
                        ordinal = ordinal.checked_add(1).unwrap();
                        (row_id, vectors.vector())
                    })
                    .collect();
                source.append(u64::try_from(frame / 3).unwrap(), &frame_rows);
                tip = tip.appended(u64::try_from(frame_rows.len()).unwrap());
                rows.push(frame_rows);
            }
            Self {
                source,
                rows,
                query,
                tip,
            }
        }

        #[must_use]
        fn pointer(
            &self,
            frame: usize,
            row: usize,
            sealed_under: SealedUnder,
        ) -> (u128, VectorPointer) {
            let (segment, frame_offset) = self.source.append_order[frame];
            let pointer = VectorPointer::new(
                segment,
                frame_offset,
                u16::try_from(row).unwrap(),
                sealed_under,
            )
            .unwrap();
            (self.rows[frame][row].0, pointer)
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
                frames: 1,
                rows: 40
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

        let (hits, report) =
            exact_scan(&space.source, &LiveRows::default(), &space.query, -1.0, 40).unwrap();
        assert_eq!(
            report,
            ScanReport {
                frames_opened: 1,
                frames_refused: 0,
                rows_scored: 40,
                rows_dropped_dead: 0,
            },
        );
        assert_eq!(report.frames_opened, allowance.frames_to_open);
        assert_eq!(report.rows_scored, allowance.rows_to_score);
        assert_eq!(space.source.opened(), vec![(0, 0)]);
        assert_scores(&hits, &space.rows[0], &space.query);

        let body = space.source.open_frame(0, 0).unwrap();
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
        let (top_ten, limited) =
            exact_scan(&space.source, &LiveRows::default(), &space.query, -1.0, 10).unwrap();
        assert_eq!(top_ten, hits[..10]);
        assert_eq!(limited, report);
    }

    #[test]
    fn a_large_space_rescores_only_the_shortlisted_frames() {
        let mut space = SpaceFixture::new(12, FRAME_MAX_ROWS);
        assert_eq!(
            space.tip,
            Tip {
                frames: 12,
                rows: 3_072
            },
        );
        let pointers: Vec<_> = [255, 0, 113, 7]
            .into_iter()
            .map(|row| space.pointer(7, row, SealedUnder::Subject))
            .collect();
        let grouped = group_by_frame(&pointers);
        let address = space.source.append_order[7];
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

        let (shortlisted, short_report) = rescore(
            &space.source,
            &LiveRows::default(),
            &pointers,
            &space.query,
            -1.0,
            4,
        )
        .unwrap();
        assert_eq!(
            short_report,
            ScanReport {
                frames_opened: 1,
                frames_refused: 0,
                rows_scored: 4,
                rows_dropped_dead: 0,
            },
        );
        assert_eq!(space.source.opened(), vec![address]);
        let wanted: BTreeSet<_> = pointers.iter().map(|&(row_id, _)| row_id).collect();
        let shortlisted_rows: Vec<_> = space.rows[7]
            .iter()
            .filter(|(row_id, _)| wanted.contains(row_id))
            .copied()
            .collect();
        assert_scores(&shortlisted, &shortlisted_rows, &space.query);

        space.source.clear_opened();
        let exact_plan = strategy(space.tip, 20_000, 4);
        assert_eq!(exact_plan, Strategy::ExactScan { frames: 12 });
        assert_eq!(
            cost(exact_plan, &grouped, space.tip),
            PlanCost {
                frames_to_open: 12,
                rows_to_score: 3_072,
            },
        );
        let (all, exact_report) = exact_scan(
            &space.source,
            &LiveRows::default(),
            &space.query,
            -1.0,
            3_072,
        )
        .unwrap();
        assert_eq!(
            exact_report,
            ScanReport {
                frames_opened: 12,
                frames_refused: 0,
                rows_scored: 3_072,
                rows_dropped_dead: 0,
            },
        );
        assert_eq!(space.source.opened(), space.source.append_order);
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
            space.pointer(3, 255, SealedUnder::Space),
            space.pointer(0, 1, SealedUnder::Subject),
            space.pointer(1, 113, SealedUnder::Subject),
            space.pointer(0, 0, SealedUnder::Subject),
            space.pointer(3, 0, SealedUnder::Space),
        ];
        assert_ne!(originals[1].0, originals[3].0);
        assert_eq!(originals[1].0 as u64, originals[3].0 as u64);
        let parsed: Vec<_> = originals
            .iter()
            .map(|&(row_id, pointer)| {
                let bytes = pointer.to_bytes();
                assert_eq!(bytes.len(), VECTOR_POINTER_BYTES);
                let decoded = VectorPointer::from_bytes(bytes).unwrap();
                assert_eq!(decoded, pointer);
                (row_id, decoded)
            })
            .collect();
        let grouped = group_by_frame(&parsed);
        assert_eq!(grouped.len(), 3);
        let mut resolved = BTreeMap::new();
        for fetch in &grouped {
            let body = space
                .source
                .open_frame(fetch.segment, fetch.frame_offset)
                .unwrap();
            let ids = row_ids(&body).unwrap();
            assert_eq!(ids.len(), FRAME_MAX_ROWS);
            for &(expected_id, row_index) in &fetch.rows {
                let found = ids[usize::from(row_index)];
                assert_eq!(found, expected_id);
                assert_eq!(resolved.insert(expected_id, found), None);
            }
        }
        assert_eq!(
            resolved,
            originals
                .iter()
                .map(|&(row_id, _)| (row_id, row_id))
                .collect(),
        );
        assert_eq!(
            space.source.opened(),
            grouped
                .iter()
                .map(|fetch| (fetch.segment, fetch.frame_offset))
                .collect::<Vec<_>>(),
        );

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
                bound: FRAME_MAX_ROWS
            }),
        );

        let short_space = SpaceFixture::new(1, 2);
        let absent = VectorPointer::new(0, 0, 2, SealedUnder::Subject).unwrap();
        match rescore(
            &short_space.source,
            &LiveRows::default(),
            &[(17, absent)],
            &short_space.query,
            -1.0,
            1,
        )
        .unwrap_err()
        {
            ScanError::RowOutOfBounds {
                segment,
                frame_offset,
                row_index,
                rows,
            } => {
                assert_eq!((segment, frame_offset, row_index, rows), (0, 0, 2, 2));
            }
            refusal => panic!("expected an absent frame row, found {refusal:?}"),
        }
    }

    #[test]
    fn a_tip_that_advanced_invalidates_a_cached_answer() {
        let mut space = SpaceFixture::new(1, 4);
        let space_id = SpaceId(uuid::Uuid::from_u128(7));
        let space_bytes = *space_id.0.as_bytes();
        let key = ResultKey::new(
            CueDigest([1; 32]),
            9,
            vec![space_bytes],
            10,
            FilterDigest([2; 32]),
        );
        let mut cache = ResultCache::with_capacity(2);
        let (hits, _) =
            exact_scan(&space.source, &LiveRows::default(), &space.query, -1.0, 10).unwrap();
        let ids: Vec<_> = hits.into_iter().map(|(row_id, _)| row_id).collect();
        let old_tip = space.tip;
        let mut state = SpaceState::new(old_tip, TombstoneBitmap::new());
        cache.put(key.clone(), vec![(space_bytes, &state)], ids.clone());
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get(&key, &[(space_bytes, &state)]), Some(ids));

        space.source.append(0, &[(u128::MAX, space.query)]);
        space.tip = space.tip.appended(1);
        state.set_tip(space.tip);
        assert_eq!(space.tip, Tip { frames: 2, rows: 5 });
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

        let (fresh, report) =
            exact_scan(&space.source, &LiveRows::default(), &space.query, -1.0, 10).unwrap();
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
        let (hits, report) = exact_scan(&space.source, &liveness, &space.query, -1.0, 40).unwrap();
        assert_eq!(
            report,
            ScanReport {
                frames_opened: 1,
                frames_refused: 0,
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

        // `Shares` cannot be built by hand: an over-100% set is
        // unrepresentable, so the expectation is the three figures and the
        // accessors are what the assertion reads.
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
            assert_eq!(read.strategy, "exact_scan");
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
            assert_eq!(serialized["spaces"][0]["strategy"], "exact_scan");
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
    fn an_empty_space_answers_without_opening_a_frame() {
        let space = SpaceFixture::new(0, 0);
        assert_eq!(space.tip, Tip::empty());
        assert_eq!(coverage(space.tip, Tip::empty()), Coverage::Empty);
        assert_eq!(
            coverage(
                space.tip,
                Tip {
                    frames: 9,
                    rows: 99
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
        let (hits, report) =
            exact_scan(&space.source, &LiveRows::default(), &space.query, -1.0, 10).unwrap();
        assert_eq!(hits, Vec::<(u128, f32)>::new());
        assert_eq!(
            report,
            ScanReport {
                frames_opened: 0,
                frames_refused: 0,
                rows_scored: 0,
                rows_dropped_dead: 0,
            },
        );
        assert_eq!(space.source.frames().unwrap(), Vec::<(u64, u64)>::new());
        assert_eq!(space.source.opened(), Vec::<(u64, u64)>::new());
        assert_eq!(coverage_name(&Coverage::Empty), "empty");
    }
}
