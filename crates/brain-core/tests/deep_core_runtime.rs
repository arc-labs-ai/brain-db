//! What brain-core's runtime value types and sizing math guarantee at their
//! edges.
//!
//! - `values`: a salience is always inside `[0, 1]`, however it is built; an
//!   occurred interval never ends at or before its start, however it is built.
//! - `ids`: a memory id orders as its wire bytes do (namespace, slot, version)
//!   and survives serde; a non-canonical statement kind shares its storage
//!   byte with a built-in kind and decodes to it.
//! - `deadline`: a request deadline is never earlier than the request for a
//!   positive budget; at the deadline every check agrees the request is out of
//!   time; the service deadline is fixed on first read.
//! - `budget`: an envelope holds its parent's bytes until the envelope and
//!   every grant from it are gone, and refuses past its own capacity; a size
//!   that overflows is refused naming its consumer.
//! - `bounds`: `resolve` satisfies `check` for any probe and any overrides; a
//!   machine below every floor resolves to the floors and then fails its
//!   reservation by name; the table is fixed on first read.
//! - `timing`: nested commit collections keep their stages apart; a cycle's
//!   percentiles and an attempt's outcome severity hold at their edges; every
//!   serde name equals its label.
//! - `time`: proleptic Gregorian leap rules hold on negative years and at the
//!   ends of `i32`, and an expression past the representable years never
//!   resolves to a wrong date.
//!
//! The process-global installs (`bounds::install`, `deadline::install`) are
//! each touched by exactly one test in this binary, so their first read is
//! the test's own.

use std::collections::HashSet;
use std::num::NonZeroU64;
use std::time::{Duration, Instant};

use brain_core::bounds::{self, MachineBounds, Overrides, Probe};
use brain_core::deadline::{self, DeadlineStage, RequestDeadline, ServiceDeadline};
use brain_core::derivation_timing::{
    add_commit_stage, commit_stage, without_commit_stages, Attempt, ClaimRefusal, CommitStage,
    CommitTimings, Cycle, Outcome, Sample, Stage,
};
use brain_core::time::{
    resolve, resolve_absolute, Alignment, CivilDateTime, Direction, EventTime, RelativeAnchor,
    SourceTime, Span, TimeError, TimeExpression, TimeExtent, TimePoint, TimePrecision, TimeUnit,
    ZoneOffset,
};
use brain_core::{
    CacheConsumer, Ceiling, MemoryBudget, MemoryId, NamespaceId, OccurredTime, Salience,
    StatementKind, MAX_SLOT_INDEX,
};
use proptest::prelude::*;

const MIB: u64 = 1024 * 1024;

mod values {
    use super::*;

    #[test]
    fn salience_clamps_infinities_and_keeps_in_range_values() {
        assert_eq!(Salience::new(f32::INFINITY).raw(), 1.0);
        assert_eq!(Salience::new(f32::NEG_INFINITY).raw(), 0.0);
        assert_eq!(Salience::new(f32::MAX).raw(), 1.0);
        assert_eq!(Salience::new(f32::MIN).raw(), 0.0);
        assert_eq!(Salience::new(-0.0).raw(), 0.0);
        assert_eq!(Salience::new(f32::MIN_POSITIVE).raw(), f32::MIN_POSITIVE);
        assert_eq!(Salience::new(1.0).raw(), 1.0);
        assert_eq!(Salience::new(0.0).raw(), 0.0);
        assert_eq!(Salience::default().raw(), 0.5);
    }

    #[test]
    fn a_nan_salience_is_held_inside_the_unit_interval() {
        let salience = Salience::new(f32::NAN);
        assert!(
            (0.0..=1.0).contains(&salience.raw()),
            "every salience filter compares against a number: {}",
            salience.raw()
        );
    }

    #[test]
    fn a_salience_in_range_round_trips_through_serde() {
        for raw in [0.0f32, 0.25, 0.5, 1.0] {
            let json = serde_json::to_string(&Salience::new(raw)).unwrap();
            let back: Salience = serde_json::from_str(&json).unwrap();
            assert_eq!(back.raw(), raw);
        }
    }

    #[test]
    fn a_decoded_salience_out_of_range_is_refused_or_clamped() {
        for json in ["5.0", "-1.0", "1.0000001", "3.4e38"] {
            if let Ok(salience) = serde_json::from_str::<Salience>(json) {
                assert!(
                    (0.0..=1.0).contains(&salience.raw()),
                    "{json} decoded to {}",
                    salience.raw()
                );
            }
        }
    }

    #[test]
    fn an_occurred_interval_spans_the_whole_i64_range_and_refuses_an_empty_one() {
        let whole =
            OccurredTime::new(i64::MIN, Some(i64::MAX), false).expect("the widest interval");
        assert_eq!(
            (whole.start_unix_nanos(), whole.end_unix_nanos()),
            (i64::MIN, Some(i64::MAX))
        );
        assert!(OccurredTime::new(i64::MAX, Some(i64::MAX), false).is_none());
        assert!(OccurredTime::new(i64::MIN, Some(i64::MIN), true).is_none());
        assert!(OccurredTime::new(0, Some(0), false).is_none());
        assert!(OccurredTime::new(0, Some(-1), false).is_none());
        assert!(
            OccurredTime::new(i64::MAX, None, true).is_some(),
            "an open interval has no end"
        );
        let instant = OccurredTime::new(i64::MIN, None, false).unwrap();
        assert_eq!(
            instant.start_after_epoch(),
            None,
            "a start before the epoch has no u64 form"
        );
        assert_eq!(
            OccurredTime::new(0, None, false)
                .unwrap()
                .start_after_epoch(),
            Some(0)
        );
    }

    #[test]
    fn a_valid_occurred_time_round_trips_through_serde() {
        for time in [
            OccurredTime::new(-5, Some(7), true).unwrap(),
            OccurredTime::new(i64::MIN, Some(i64::MAX), false).unwrap(),
            OccurredTime::new(42, None, false).unwrap(),
        ] {
            let json = serde_json::to_string(&time).unwrap();
            assert_eq!(serde_json::from_str::<OccurredTime>(&json).unwrap(), time);
        }
    }

    #[test]
    fn an_occurred_bound_past_i64_is_refused_by_decoding() {
        for json in [
            r#"{"start_unix_nanos":0,"end_unix_nanos":9223372036854775808,"approximate":false}"#,
            r#"{"start_unix_nanos":-9223372036854775809,"end_unix_nanos":null,"approximate":false}"#,
        ] {
            assert!(
                serde_json::from_str::<OccurredTime>(json).is_err(),
                "{json}"
            );
        }
    }

    #[test]
    fn decoding_refuses_an_occurred_interval_that_ends_at_or_before_its_start() {
        for json in [
            r#"{"start_unix_nanos":10,"end_unix_nanos":5,"approximate":false}"#,
            r#"{"start_unix_nanos":10,"end_unix_nanos":10,"approximate":true}"#,
            r#"{"start_unix_nanos":9223372036854775807,"end_unix_nanos":-9223372036854775808,"approximate":false}"#,
        ] {
            assert!(
                serde_json::from_str::<OccurredTime>(json).is_err(),
                "{json} decoded to an interval OccurredTime::new refuses"
            );
        }
    }
}

mod ids {
    use super::*;

    fn packed() -> impl Strategy<Value = MemoryId> {
        (any::<u32>(), 0..=MAX_SLOT_INDEX, any::<u32>())
            .prop_map(|(namespace, slot, version)| MemoryId::pack(namespace, slot, version))
    }

    proptest! {
        #[test]
        fn memory_ids_order_as_their_wire_bytes_do(a in any::<u128>(), b in any::<u128>()) {
            let (a, b) = (MemoryId::from_raw(a), MemoryId::from_raw(b));
            prop_assert_eq!(a.cmp(&b), a.to_be_bytes().cmp(&b.to_be_bytes()));
        }

        #[test]
        fn packed_ids_order_by_namespace_then_slot_then_version(a in packed(), b in packed()) {
            let key = |id: MemoryId| (id.namespace(), id.slot(), id.version());
            prop_assert_eq!(a.cmp(&b), key(a).cmp(&key(b)));
        }

        #[test]
        fn a_memory_id_round_trips_through_serde_json(raw in any::<u128>()) {
            let id = MemoryId::from_raw(raw);
            let json = serde_json::to_string(&id).unwrap();
            prop_assert_eq!(serde_json::from_str::<MemoryId>(&json).unwrap(), id);
        }

        #[test]
        fn a_packed_id_has_no_reserved_bits_and_unpacks_to_its_fields(
            namespace in any::<u32>(),
            slot in 0..=MAX_SLOT_INDEX,
            version in any::<u32>(),
        ) {
            let id = MemoryId::pack(namespace, slot, version);
            prop_assert_eq!(id.reserved(), 0);
            prop_assert_eq!((id.namespace(), id.slot(), id.version()), (NamespaceId(namespace), slot, version));
            prop_assert_eq!(MemoryId::from_be_bytes(id.to_be_bytes()), id);
        }
    }

    #[test]
    fn an_id_above_u64_survives_serde_json_exactly() {
        let id = MemoryId::pack(u32::MAX, MAX_SLOT_INDEX, u32::MAX);
        assert!(id.raw() > u128::from(u64::MAX));
        let json = serde_json::to_string(&id).unwrap();
        assert_eq!(
            json,
            id.raw().to_string(),
            "a bare integer, not a string or an array"
        );
        assert_eq!(serde_json::from_str::<MemoryId>(&json).unwrap(), id);
    }

    #[test]
    fn an_id_with_reserved_bits_names_a_different_id_than_its_fields_pack_to() {
        let canonical = MemoryId::pack(7, 9, 3);
        let mut bytes = canonical.to_be_bytes();
        bytes[15] = 1;
        let reserved = MemoryId::from_be_bytes(bytes);
        assert_eq!(reserved.reserved(), 1);
        assert_eq!(
            (reserved.namespace(), reserved.slot(), reserved.version()),
            (canonical.namespace(), canonical.slot(), canonical.version())
        );
        assert_ne!(
            reserved, canonical,
            "reserved bits are never silently dropped"
        );
        assert!(
            reserved > canonical,
            "and sort right after the canonical id"
        );
    }

    #[test]
    fn a_slot_past_48_bits_is_masked_on_pack() {
        let id = MemoryId::pack(1, MAX_SLOT_INDEX + 2, 5);
        assert_eq!(id.slot(), 1);
        assert_eq!((id.namespace(), id.version()), (NamespaceId(1), 5));
        assert!(MemoryId::NULL.is_null());
        assert!(!MemoryId::pack(0, 0, 1).is_null());
    }

    #[test]
    fn a_non_canonical_kind_shares_its_byte_with_a_built_in_and_decodes_to_it() {
        for byte in 0..StatementKind::FIRST_CUSTOM_BYTE {
            let custom = StatementKind::Custom(byte);
            let builtin = StatementKind::from_u8(byte);
            assert!(
                builtin.is_builtin() && builtin.is_canonical(),
                "{builtin:?}"
            );
            assert!(!custom.is_canonical(), "{custom:?}");
            assert_eq!(custom.as_u8(), builtin.as_u8(), "one storage byte");
            assert_eq!(
                StatementKind::from_u8(custom.as_u8()),
                builtin,
                "a stored non-canonical kind reads back as the built-in"
            );
            // In memory the two are distinct values: a caller must canonicalize
            // through the byte before using a kind as a key or on the wire.
            assert_ne!(custom, builtin);
            let keys: HashSet<_> = [custom, builtin].into_iter().collect();
            assert_eq!(keys.len(), 2);
            assert_ne!(
                serde_json::to_string(&custom).unwrap(),
                serde_json::to_string(&builtin).unwrap()
            );
        }
    }

    #[test]
    fn every_custom_byte_is_canonical_and_round_trips() {
        for byte in StatementKind::FIRST_CUSTOM_BYTE..=u8::MAX {
            let kind = StatementKind::from_u8(byte);
            assert_eq!(kind, StatementKind::Custom(byte));
            assert!(kind.is_canonical() && !kind.is_builtin());
            assert_eq!(kind.as_u8(), byte);
            let json = serde_json::to_string(&kind).unwrap();
            assert_eq!(serde_json::from_str::<StatementKind>(&json).unwrap(), kind);
        }
    }
}

mod deadline_edges {
    use super::*;

    #[test]
    fn the_widest_wire_budget_expires_exactly_that_far_ahead() {
        let now = Instant::now();
        let widest = Duration::from_millis(u64::from(u32::MAX));
        let deadline = RequestDeadline::resolve(now, Some(widest), ServiceDeadline::DEFAULT);
        assert_eq!(deadline.remaining(now), widest);
        assert!(deadline.check(now, DeadlineStage::Execute).is_ok());
    }

    #[test]
    fn a_client_budget_wins_over_the_service_default_even_when_shorter() {
        let now = Instant::now();
        let service = ServiceDeadline::new(Duration::from_secs(30)).unwrap();
        let short = RequestDeadline::resolve(now, Some(Duration::from_millis(1)), service);
        assert_eq!(short.remaining(now), Duration::from_millis(1));
        let fallback = RequestDeadline::resolve(now, None, service);
        assert_eq!(fallback.remaining(now), Duration::from_secs(30));
        assert!(
            ServiceDeadline::new(Duration::ZERO).is_none(),
            "no request meets a zero default"
        );
    }

    #[test]
    fn a_budget_too_long_to_represent_never_expires_the_request_at_once() {
        let now = Instant::now();
        let deadline = RequestDeadline::resolve(now, Some(Duration::MAX), ServiceDeadline::DEFAULT);
        assert!(
            deadline.check(now, DeadlineStage::CueEmbed).is_ok(),
            "an effectively unbounded budget is not an expired one"
        );
        assert!(deadline.remaining(now) > Duration::from_secs(365 * 24 * 60 * 60));
    }

    #[test]
    fn at_the_deadline_the_request_is_out_of_time() {
        let now = Instant::now();
        let deadline = RequestDeadline::resolve(
            now,
            Some(Duration::from_millis(5)),
            ServiceDeadline::DEFAULT,
        );
        let at = deadline.expires_at();
        let exceeded = deadline.check(at, DeadlineStage::Residency).unwrap_err();
        assert_eq!(exceeded.stage, DeadlineStage::Residency);
        assert_eq!(
            exceeded.to_string(),
            "request deadline elapsed during residency"
        );
        assert_eq!(deadline.remaining(at), Duration::ZERO);
        let just_before = at.checked_sub(Duration::from_nanos(1)).unwrap();
        assert!(deadline
            .check(just_before, DeadlineStage::Residency)
            .is_ok());
        assert!(
            !deadline.admits_attempt(at, Duration::ZERO, Duration::from_nanos(1)),
            "an attempt that takes any time cannot end by a deadline that has arrived"
        );
        assert!(
            deadline.admits_attempt(at, Duration::ZERO, Duration::ZERO),
            "only a zero-length attempt ends exactly at the deadline"
        );
        assert!(deadline.admits_attempt(now, Duration::from_millis(2), Duration::from_millis(3)));
        assert!(!deadline.admits_attempt(now, Duration::from_millis(2), Duration::from_millis(4)));
        assert!(
            !deadline.admits_attempt(now, Duration::MAX, Duration::ZERO),
            "an overflowing wait is refused"
        );
    }

    #[test]
    fn a_stage_started_after_the_deadline_ends_at_the_deadline_with_no_time_left() {
        let now = Instant::now();
        let deadline = RequestDeadline::at(now);
        let later = now + Duration::from_millis(50);
        let until = deadline.stage_until(later, deadline::StageShare::rest());
        assert_eq!(until, deadline.expires_at());
        assert!(
            until < later,
            "the stage deadline is already behind the caller"
        );
        assert_eq!(
            until.saturating_duration_since(later),
            Duration::ZERO,
            "a caller measuring the wait gets none, not a panic"
        );
        assert_eq!(deadline.remaining(later), Duration::ZERO);
    }

    #[test]
    fn the_service_deadline_is_fixed_on_first_read() {
        let first = deadline::service();
        assert_eq!(
            first,
            ServiceDeadline::DEFAULT,
            "a process that never installed reads the default"
        );
        let other = ServiceDeadline::new(Duration::from_secs(1)).unwrap();
        assert!(
            !deadline::install(other),
            "an install after the first read is refused"
        );
        assert_eq!(deadline::service(), first);
    }
}

mod budget {
    use super::*;

    fn envelope(parent: &MemoryBudget, bytes: u64) -> MemoryBudget {
        parent
            .reserve_envelope(
                CacheConsumer::DerivationInFlight,
                NonZeroU64::new(bytes).unwrap(),
            )
            .expect("the parent holds the envelope")
    }

    #[test]
    fn an_envelope_refuses_past_its_own_capacity_whatever_its_parent_has_left() {
        let parent = MemoryBudget::from_sensed(Some(100 * MIB));
        let child = envelope(&parent, 10 * MIB);
        assert_eq!(
            child.ceiling(),
            Ceiling::Sensed(NonZeroU64::new(10 * MIB).unwrap())
        );
        assert_eq!(
            parent.reserved_by(CacheConsumer::DerivationInFlight),
            10 * MIB
        );
        let refusal = child
            .reserve(CacheConsumer::DerivationInFlight, 10 * MIB + 1)
            .unwrap_err();
        assert_eq!(
            (refusal.consumer(), refusal.requested(), refusal.available()),
            (CacheConsumer::DerivationInFlight, 10 * MIB + 1, 10 * MIB)
        );
        let full = child
            .reserve(CacheConsumer::DerivationInFlight, 10 * MIB)
            .unwrap();
        assert_eq!(child.headroom_bytes(), Some(0));
        assert_eq!(
            parent.reserved_bytes(),
            10 * MIB,
            "a child grant charges the parent nothing more"
        );
        drop(full);
        assert_eq!(child.reserved_bytes(), 0);
        assert_eq!(
            parent.reserved_bytes(),
            10 * MIB,
            "the envelope still holds its capacity"
        );
    }

    #[test]
    fn an_envelopes_bytes_return_only_after_the_envelope_and_every_grant_are_gone() {
        let parent = MemoryBudget::from_sensed(Some(100 * MIB));
        let child = envelope(&parent, 40 * MIB);
        let clone = child.clone();
        let grant = child
            .reserve(CacheConsumer::DerivationInFlight, 5 * MIB)
            .unwrap();
        drop(child);
        assert_eq!(
            parent.reserved_bytes(),
            40 * MIB,
            "a clone keeps the envelope"
        );
        drop(clone);
        assert_eq!(
            parent.reserved_bytes(),
            40 * MIB,
            "a live grant keeps the envelope"
        );
        assert!(
            parent
                .reserve(CacheConsumer::MetadataPageCaches, 60 * MIB + 1)
                .is_err(),
            "the parent never re-grants bytes a child grant still uses"
        );
        assert_eq!(grant.bytes(), 5 * MIB);
        drop(grant);
        assert_eq!(parent.reserved_bytes(), 0);
        assert_eq!(parent.reserved_by(CacheConsumer::DerivationInFlight), 0);
        assert!(parent
            .reserve(CacheConsumer::MetadataPageCaches, 100 * MIB)
            .is_ok());
    }

    #[test]
    fn an_envelope_the_parent_cannot_hold_is_refused_and_changes_nothing() {
        let parent = MemoryBudget::from_sensed(Some(10 * MIB));
        let _held = parent
            .reserve(CacheConsumer::EmbeddingCache, 4 * MIB)
            .unwrap();
        let refusal = parent
            .reserve_envelope(
                CacheConsumer::DerivationInFlight,
                NonZeroU64::new(6 * MIB + 1).unwrap(),
            )
            .unwrap_err();
        assert_eq!(
            (refusal.consumer(), refusal.requested(), refusal.available()),
            (CacheConsumer::DerivationInFlight, 6 * MIB + 1, 6 * MIB)
        );
        assert_eq!(parent.reserved_bytes(), 4 * MIB);
        assert_eq!(parent.reserved_by(CacheConsumer::DerivationInFlight), 0);
        let exact = envelope(&parent, 6 * MIB);
        assert_eq!(parent.headroom_bytes(), Some(0));
        drop(exact);
        assert_eq!(parent.headroom_bytes(), Some(6 * MIB));
    }

    #[test]
    fn a_size_that_overflows_or_is_zero_is_refused_naming_its_consumer() {
        let sensed = MemoryBudget::from_sensed(Some(100 * MIB));
        let unsensed = MemoryBudget::from_sensed(None);
        let consumer = CacheConsumer::StatsRebuildScans;
        for budget in [&sensed, &unsensed] {
            let overflow = budget.reserve_instances(consumer, u64::MAX, 2).unwrap_err();
            assert_eq!(
                (overflow.consumer(), overflow.requested()),
                (consumer, u64::MAX)
            );
            assert_eq!(
                budget.reserved_bytes(),
                0,
                "a refused reservation changes nothing"
            );
            for (bytes, instances, requested) in [(0, 5, 0), (5, 0, 0), (u64::MAX, 2, u64::MAX)] {
                let refusal = budget
                    .instance_capacity(consumer, bytes, instances)
                    .unwrap_err();
                assert_eq!(
                    (refusal.consumer(), refusal.requested()),
                    (consumer, requested),
                    "{bytes} x {instances}"
                );
            }
            assert_eq!(budget.instance_capacity(consumer, 3, 7).unwrap().get(), 21);
        }
        let overflow = sensed.reserve_instances(consumer, u64::MAX, 2).unwrap_err();
        assert_eq!(overflow.available(), 100 * MIB);
        let _held = unsensed.reserve(CacheConsumer::EmbeddingCache, 10).unwrap();
        let overflow = unsensed
            .reserve_instances(consumer, u64::MAX, 2)
            .unwrap_err();
        assert_eq!(overflow.available(), u64::MAX - 10);
    }

    #[test]
    fn an_unsensed_ledger_counts_up_to_u64_and_refuses_past_it() {
        let budget = MemoryBudget::from_sensed(Some(0));
        assert_eq!(
            budget.ceiling(),
            Ceiling::Unsensed,
            "a zero reading is no reading"
        );
        let big = budget
            .reserve(CacheConsumer::ResidentSpaces, u64::MAX - 1)
            .unwrap();
        let last = budget.reserve(CacheConsumer::SpaceGraphs, 1).unwrap();
        let refusal = budget.reserve(CacheConsumer::SpaceGraphs, 1).unwrap_err();
        assert_eq!((refusal.requested(), refusal.available()), (1, 0));
        assert_eq!(budget.headroom_bytes(), None);
        drop((big, last));
        assert_eq!(budget.reserved_bytes(), 0);
    }
}

mod bounds_math {
    use super::*;

    /// The shares the server's machine sensor hands `resolve` for a machine
    /// of `memory` bytes.
    fn sensed(memory: u64, cores: usize, shards: usize) -> Probe {
        Probe {
            cores: Some(cores),
            available_memory_bytes: Some(memory),
            derivation_share_bytes: Some(memory / 10),
            metadata_cache_share_bytes: Some(memory / 100 * 15),
            llm_cache_share_bytes: Some(memory / 100 * 5),
            text_writer_heap_share_bytes: Some(memory / 10),
            space_records_cache_share_bytes: Some(memory / 100 * 10),
            shards,
            ..Probe::unconfigured()
        }
    }

    fn edge_usize() -> impl Strategy<Value = usize> {
        prop_oneof![
            Just(0usize),
            Just(1usize),
            Just(2usize),
            Just(usize::MAX),
            0usize..=4_096,
            any::<usize>(),
        ]
    }

    fn edge_u64() -> impl Strategy<Value = u64> {
        prop_oneof![
            Just(0u64),
            Just(1u64),
            Just(8 * MIB),
            Just(u64::MAX),
            0u64..=64 * 1024 * MIB,
            any::<u64>(),
        ]
    }

    fn sensed_usize() -> impl Strategy<Value = Option<usize>> {
        prop::option::weighted(0.8, edge_usize())
    }

    fn sensed_u64() -> impl Strategy<Value = Option<u64>> {
        prop::option::weighted(0.8, edge_u64())
    }

    /// A boot flush measurement: absent, instant, a real device's range, and
    /// the extremes whose microsecond and nanosecond figures saturate.
    fn sensed_flush() -> impl Strategy<Value = Option<Duration>> {
        prop::option::weighted(
            0.8,
            prop_oneof![
                Just(Duration::ZERO),
                Just(Duration::from_nanos(1)),
                Just(Duration::from_micros(300)),
                Just(Duration::from_millis(10)),
                Just(Duration::MAX),
                any::<u64>().prop_map(Duration::from_nanos),
                any::<u64>().prop_map(Duration::from_secs),
            ],
        )
    }

    /// Every probe, with the shard count kept to what a host can run: the
    /// thread tally past that is the ignored overflow test below.
    fn probes() -> impl Strategy<Value = Probe> {
        (
            (sensed_usize(), sensed_u64(), sensed_u64(), sensed_u64()),
            (sensed_u64(), sensed_u64(), sensed_u64()),
            (edge_u64(), edge_u64(), sensed_flush()),
            (sensed_usize(), 0usize..=65_536, edge_usize()),
        )
            .prop_map(
                |(
                    (cores, available, derivation, metadata),
                    (llm, text, records),
                    (graph_share, embedding, flush),
                    (fds, shards, writers),
                )| Probe {
                    cores,
                    available_memory_bytes: available,
                    derivation_share_bytes: derivation,
                    metadata_cache_share_bytes: metadata,
                    llm_cache_share_bytes: llm,
                    text_writer_heap_share_bytes: text,
                    space_records_cache_share_bytes: records,
                    space_graph_cache_share_bytes: graph_share,
                    embedding_cache_bytes: embedding,
                    fd_soft_limit: fds,
                    wal_flush_latency: flush,
                    shards,
                    text_writers_per_shard: writers,
                },
            )
    }

    fn overrides() -> impl Strategy<Value = Overrides> {
        (sensed_usize(), sensed_usize(), sensed_u64()).prop_map(
            |(llm_fanout, inflight_memories_ceiling, derivation_preparation_bytes)| Overrides {
                llm_fanout,
                inflight_memories_ceiling,
                derivation_preparation_bytes,
            },
        )
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(2_048))]

        #[test]
        fn any_probe_and_any_overrides_resolve_to_a_table_that_passes_check(
            probe in probes(),
            overrides in overrides(),
        ) {
            let table = bounds::resolve(&probe, &overrides);
            prop_assert_eq!(bounds::check(&table), Ok(()), "{:?} {:?} -> {:?}", probe, overrides, table);
            prop_assert_eq!(table, bounds::resolve(&probe, &overrides), "resolve is pure");
            prop_assert!(table.shards >= 1);
            prop_assert!(table.blocking_lanes_min >= 1);
            prop_assert!(table.blocking_lanes_ceiling >= table.blocking_lanes_min);
            prop_assert!(table.requests_per_shard >= bounds::MIN_REQUESTS_PER_SHARD);

            // The request lane is Little's law over the shard's cores and the
            // boot flush: without a flush measurement or a memory reading it is
            // one request per core; the flush only ever widens it; a sensed
            // memory slice caps it; the floor holds throughout.
            prop_assert_eq!(
                table.wal_flush_latency_us,
                probe.wal_flush_latency.map(|flush| u64::try_from(flush.as_micros()).unwrap_or(u64::MAX))
            );
            let slice = bounds::dispatch_slice_for(probe.available_memory_bytes, table.shards);
            let per_core = table.cores_per_shard.min(slice.unwrap_or(usize::MAX)).max(bounds::MIN_REQUESTS_PER_SHARD);
            if probe.wal_flush_latency.is_none() || slice.is_none() {
                prop_assert_eq!(table.requests_per_shard, per_core);
            } else {
                prop_assert!(table.requests_per_shard >= per_core);
            }
            if let Some(slice) = slice {
                prop_assert!(table.requests_per_shard <= slice.max(bounds::MIN_REQUESTS_PER_SHARD));
            }
            prop_assert!(table.llm_fanout >= 1 && table.inflight_memories >= 1);
            prop_assert!(table.open_namespace_stores_per_shard >= 1);
            prop_assert!((bounds::MIN_CONNECTIONS..=bounds::MAX_CONNECTIONS).contains(&table.max_connections));
            prop_assert!(table.derivation_budget_bytes >= bounds::MIN_DERIVATION_BUDGET_BYTES);
            prop_assert!(table.derivation_provider_budget_bytes() <= table.derivation_budget_bytes);

            // The SpaceGraphs share is granted once: each shard's ANN budget
            // is its even slice of the share, at least one byte, and the
            // shards together never hold more than the share (or one byte each).
            let shard_count = probe.shards.max(1) as u64;
            let graph_share = probe.space_graph_cache_share_bytes;
            let grant = table.space_graph_cache_bytes_per_store;
            prop_assert_eq!(grant, (graph_share / shard_count).max(1));
            prop_assert!(grant.checked_mul(shard_count).is_some_and(|total| total <= graph_share.max(shard_count)));
        }
    }

    #[test]
    fn a_shard_count_at_the_top_of_usize_resolves_without_overflow() {
        for shards in [usize::MAX, usize::MAX - 1, usize::MAX - 3] {
            for cores in [None, Some(1), Some(usize::MAX)] {
                let probe = Probe {
                    cores,
                    shards,
                    ..Probe::unconfigured()
                };
                let table = bounds::resolve(&probe, &Overrides::default());
                assert_eq!(
                    bounds::check(&table),
                    Ok(()),
                    "shards {shards} cores {cores:?}"
                );
            }
        }
    }

    #[test]
    fn the_provider_budget_of_any_resolved_table_is_within_its_derivation_budget() {
        let probe = Probe {
            shards: usize::MAX / 2,
            ..Probe::unconfigured()
        };
        let table = bounds::resolve(
            &Probe {
                cores: Some(1),
                ..probe
            },
            &Overrides::default(),
        );
        assert!(table.derivation_provider_budget_bytes() <= table.derivation_budget_bytes);
    }

    #[test]
    fn a_zero_memory_reading_resolves_like_no_reading() {
        let unsensed = Probe {
            cores: Some(1),
            ..Probe::unconfigured()
        };
        let zero = Probe {
            available_memory_bytes: Some(0),
            derivation_share_bytes: Some(0),
            metadata_cache_share_bytes: Some(0),
            llm_cache_share_bytes: Some(0),
            text_writer_heap_share_bytes: Some(0),
            space_records_cache_share_bytes: Some(0),
            ..unsensed
        };
        let none_table = bounds::resolve(&unsensed, &Overrides::default());
        let zero_table = bounds::resolve(&zero, &Overrides::default());
        assert_eq!(
            zero_table.available_memory_bytes,
            Some(0),
            "the reading is reported as sensed"
        );
        assert_eq!(
            MachineBounds {
                available_memory_bytes: None,
                ..zero_table
            },
            none_table
        );
    }

    #[test]
    fn a_machine_below_every_floor_resolves_to_the_floors() {
        for memory in [1, 8 * MIB] {
            let table = bounds::resolve(&sensed(memory, 1, 1), &Overrides::default());
            assert_eq!(bounds::check(&table), Ok(()), "{memory}");
            assert_eq!(table.open_namespace_stores_per_shard, 1, "{memory}");
            assert_eq!(
                table.shard_metadata_cache_bytes_per_store,
                bounds::MIN_METADATA_PAGE_CACHE_BYTES
            );
            assert_eq!(table.llm_page_cache_bytes, bounds::MIN_LLM_PAGE_CACHE_BYTES);
            assert_eq!(
                table.text_writer_heap_bytes,
                bounds::MIN_TEXT_WRITER_HEAP_BYTES
            );
            assert_eq!(
                table.derivation_budget_bytes,
                bounds::MIN_DERIVATION_BUDGET_BYTES
            );
            assert_eq!(table.blocking_lanes_min, 1);
        }
    }

    #[test]
    fn a_machine_below_every_floor_fails_its_reservation_by_name() {
        let table = bounds::resolve(&sensed(1, 1, 1), &Overrides::default());
        let budget = MemoryBudget::from_sensed(table.available_memory_bytes);
        let refusal = budget
            .reserve_instances(
                CacheConsumer::MetadataPageCaches,
                table.metadata_page_cache_bytes,
                table.shards as u64,
            )
            .unwrap_err();
        assert_eq!(
            (refusal.consumer(), refusal.requested(), refusal.available()),
            (
                CacheConsumer::MetadataPageCaches,
                table.metadata_page_cache_bytes,
                1
            )
        );
        assert!(
            refusal.to_string().contains("metadata_page_caches"),
            "{refusal}"
        );

        let table = bounds::resolve(&sensed(8 * MIB, 1, 1), &Overrides::default());
        let budget = MemoryBudget::from_sensed(table.available_memory_bytes);
        let derivation = budget
            .reserve(
                CacheConsumer::DerivationInFlight,
                table.derivation_budget_bytes,
            )
            .expect("the derivation floor is exactly the machine");
        let refusal = budget
            .reserve(
                CacheConsumer::MetadataPageCaches,
                table.metadata_page_cache_bytes,
            )
            .unwrap_err();
        assert_eq!(
            (refusal.consumer(), refusal.available()),
            (CacheConsumer::MetadataPageCaches, 0)
        );
        drop(derivation);
    }

    #[test]
    fn the_sizing_table_is_fixed_on_first_read() {
        let first = *bounds::active();
        assert_eq!(
            first,
            MachineBounds::default(),
            "a process that never installed reads the default"
        );
        let other = bounds::resolve(&sensed(64 * 1024 * MIB, 16, 4), &Overrides::default());
        assert_ne!(other, first);
        assert!(
            !bounds::install(other),
            "an install after the first read is refused, not applied"
        );
        assert_eq!(*bounds::active(), first);
    }
}

mod timing {
    use super::*;

    const MS: Duration = Duration::from_millis(1);

    fn sample(elapsed: Duration, outcome: Outcome) -> Sample {
        Sample { elapsed, outcome }
    }

    mod commit_collection {
        use super::*;

        #[test]
        fn a_nested_collection_keeps_its_stages_out_of_the_outer_record() {
            let mut outer = CommitTimings::new();
            let mut inner = CommitTimings::new();
            outer.collect(|| {
                add_commit_stage(CommitStage::Wal, 5 * MS);
                inner.collect(|| add_commit_stage(CommitStage::Apply, 7 * MS));
                add_commit_stage(CommitStage::Hype, 2 * MS);
            });
            assert_eq!(outer.get(CommitStage::Wal), Some(5 * MS));
            assert_eq!(
                outer.get(CommitStage::Hype),
                Some(2 * MS),
                "the outer record resumes after the inner one"
            );
            assert_eq!(
                outer.get(CommitStage::Apply),
                None,
                "the inner record's stage is its own"
            );
            assert_eq!(inner.get(CommitStage::Apply), Some(7 * MS));
            assert_eq!(inner.get(CommitStage::Wal), None);
            add_commit_stage(CommitStage::Wal, MS);
            assert_eq!(
                outer.get(CommitStage::Wal),
                Some(5 * MS),
                "nothing collects after both end"
            );
        }

        #[test]
        fn a_pause_inside_an_inner_collection_resumes_the_inner_one() {
            let mut outer = CommitTimings::new();
            let mut inner = CommitTimings::new();
            outer.collect(|| {
                inner.collect(|| {
                    add_commit_stage(CommitStage::Seal, MS);
                    without_commit_stages(|| add_commit_stage(CommitStage::Backlog, 9 * MS));
                    add_commit_stage(CommitStage::History, 3 * MS);
                });
            });
            assert_eq!(inner.get(CommitStage::Seal), Some(MS));
            assert_eq!(
                inner.get(CommitStage::History),
                Some(3 * MS),
                "the pause restored the inner record"
            );
            assert_eq!(
                inner.get(CommitStage::Backlog),
                None,
                "paused work is untimed"
            );
            for stage in CommitStage::ALL {
                assert_eq!(
                    outer.get(stage),
                    None,
                    "{stage:?} leaked into the outer record"
                );
            }
        }

        #[test]
        fn a_stage_with_no_collection_is_dropped_and_its_work_still_runs() {
            add_commit_stage(CommitStage::RedbCommit, 4 * MS);
            assert_eq!(commit_stage(CommitStage::RedbCommit, || 11), 11);
            let mut timings = CommitTimings::new();
            timings.collect(|| {});
            for stage in CommitStage::ALL {
                assert_eq!(timings.get(stage), None, "{stage:?}");
            }
        }

        #[test]
        fn a_collection_adds_to_the_stages_a_record_already_holds() {
            let mut timings = CommitTimings::new();
            timings.add(CommitStage::Wal, MS);
            timings.add(CommitStage::Staging, Duration::ZERO);
            timings.collect(|| {
                add_commit_stage(CommitStage::Wal, 2 * MS);
                add_commit_stage(CommitStage::Wal, Duration::MAX);
            });
            assert_eq!(
                timings.get(CommitStage::Wal),
                Some(Duration::MAX),
                "a stage's sum saturates"
            );
            assert_eq!(
                timings.get(CommitStage::Staging),
                Some(Duration::ZERO),
                "a stage timed at zero is still timed"
            );
        }
    }

    mod percentiles {
        use super::*;

        #[test]
        fn an_empty_cycle_has_no_percentile() {
            let cycle = Cycle::new();
            for pct in [0, 1, 50, 95, 100, 101] {
                assert_eq!(cycle.percentile(Stage::Compose, pct), None, "p{pct}");
            }
        }

        #[test]
        fn percentile_ranks_round_up_to_the_bucket_that_holds_them() {
            let cycle = Cycle::new();
            for _ in 0..50 {
                cycle.add(Stage::Ground, sample(MS, Outcome::Success));
            }
            for _ in 0..50 {
                cycle.add(Stage::Ground, sample(10 * 1_000 * MS, Outcome::Failed));
            }
            assert_eq!(
                cycle.percentile(Stage::Ground, 0),
                None,
                "p0 ranks no sample"
            );
            assert_eq!(cycle.percentile(Stage::Ground, 1), Some(1));
            assert_eq!(cycle.percentile(Stage::Ground, 50), Some(1));
            assert_eq!(cycle.percentile(Stage::Ground, 51), Some(10_000));
            assert_eq!(cycle.percentile(Stage::Ground, 100), Some(10_000));
            assert_eq!(
                cycle.percentile(Stage::Ground, 101),
                None,
                "past 100 ranks past every sample"
            );
            assert_eq!(
                cycle.percentile(Stage::Segment, 50),
                None,
                "stages are counted apart"
            );
        }

        #[test]
        fn a_sample_on_a_bucket_edge_counts_in_that_bucket() {
            let cycle = Cycle::new();
            cycle.add(Stage::Detect, sample(MS, Outcome::Success));
            assert_eq!(cycle.percentile(Stage::Detect, 100), Some(1));
            let cycle = Cycle::new();
            cycle.add(
                Stage::Detect,
                sample(MS + Duration::from_nanos(1), Outcome::Success),
            );
            assert_eq!(cycle.percentile(Stage::Detect, 100), Some(2));
            let cycle = Cycle::new();
            cycle.add(Stage::Detect, sample(Duration::ZERO, Outcome::Cancelled));
            assert_eq!(cycle.percentile(Stage::Detect, 100), Some(1));
        }

        #[test]
        fn samples_past_the_last_edge_read_as_the_overflow_value() {
            let cycle = Cycle::new();
            cycle.add(
                Stage::SafetyNet,
                sample(Duration::from_secs(300) + MS, Outcome::Deadline),
            );
            cycle.add(Stage::SafetyNet, sample(Duration::MAX, Outcome::Deadline));
            assert_eq!(cycle.percentile(Stage::SafetyNet, 50), Some(300_001));
            assert_eq!(cycle.percentile(Stage::SafetyNet, 100), Some(300_001));
            let edge = Cycle::new();
            edge.add(
                Stage::SafetyNet,
                sample(Duration::from_secs(300), Outcome::Success),
            );
            assert_eq!(edge.percentile(Stage::SafetyNet, 100), Some(300_000));
        }

        #[test]
        fn skipped_samples_are_never_ranked() {
            let cycle = Cycle::new();
            for _ in 0..10 {
                cycle.add(
                    Stage::Compose,
                    sample(Duration::from_secs(600), Outcome::Skipped),
                );
            }
            assert_eq!(cycle.percentile(Stage::Compose, 100), None);
            cycle.add(Stage::Compose, sample(2 * MS, Outcome::Success));
            assert_eq!(cycle.percentile(Stage::Compose, 100), Some(2));
            assert_eq!(cycle.percentile(Stage::Compose, 1), Some(2));
        }
    }

    mod attempts {
        use super::*;

        #[test]
        fn outcomes_rank_from_skipped_to_failed() {
            for pair in Outcome::ALL.windows(2) {
                assert!(pair[0] < pair[1], "{:?} < {:?}", pair[0], pair[1]);
            }
        }

        #[test]
        fn a_stage_keeps_its_most_severe_outcome_and_sums_its_time() {
            let attempt = Attempt::new();
            attempt.add(Stage::Compose, MS, Outcome::Failed);
            attempt.add(Stage::Compose, 2 * MS, Outcome::Cancelled);
            attempt.add(Stage::Compose, 3 * MS, Outcome::Success);
            let compose = attempt.sample(Stage::Compose);
            assert_eq!(
                (compose.elapsed, compose.outcome),
                (6 * MS, Outcome::Failed)
            );

            attempt.add(Stage::Segment, MS, Outcome::Cancelled);
            attempt.add(Stage::Segment, MS, Outcome::Success);
            assert_eq!(attempt.sample(Stage::Segment).outcome, Outcome::Cancelled);

            attempt.add(Stage::Detect, MS, Outcome::Deadline);
            attempt.add(Stage::Detect, MS, Outcome::Deferred);
            assert_eq!(attempt.sample(Stage::Detect).outcome, Outcome::Deadline);

            let untouched = attempt.sample(Stage::Ground);
            assert_eq!(
                (untouched.elapsed, untouched.outcome),
                (Duration::ZERO, Outcome::Skipped)
            );

            attempt.add(Stage::HintWait, Duration::MAX, Outcome::Success);
            attempt.add(Stage::HintWait, MS, Outcome::Success);
            assert_eq!(
                attempt.sample(Stage::HintWait).elapsed,
                Duration::MAX,
                "time saturates"
            );
        }

        #[test]
        fn excluding_more_than_elapsed_records_zero_not_an_underflow() {
            let attempt = Attempt::new();
            attempt
                .start(Stage::LocateValidate)
                .finish_excluding(Outcome::Success, Duration::from_secs(3_600));
            let sample = attempt.sample(Stage::LocateValidate);
            assert_eq!(
                (sample.elapsed, sample.outcome),
                (Duration::ZERO, Outcome::Success)
            );
        }

        #[test]
        fn a_timer_dropped_unfinished_never_lowers_a_failed_stage() {
            let attempt = Attempt::new();
            attempt.add(Stage::Ground, MS, Outcome::Failed);
            drop(attempt.start(Stage::Ground));
            assert_eq!(attempt.sample(Stage::Ground).outcome, Outcome::Failed);
            drop(attempt.start(Stage::Segment));
            assert_eq!(attempt.sample(Stage::Segment).outcome, Outcome::Cancelled);
            attempt.start(Stage::Detect).finish(Outcome::Deferred);
            assert_eq!(
                attempt.sample(Stage::Detect).outcome,
                Outcome::Deferred,
                "a finished timer is not also cancelled"
            );
        }
    }

    mod labels {
        use super::*;

        fn serde_name<T: serde::Serialize>(value: &T) -> String {
            serde_json::to_value(value)
                .unwrap()
                .as_str()
                .expect("a unit variant serializes as a string")
                .to_owned()
        }

        #[test]
        fn every_stage_serializes_as_its_label_and_round_trips() {
            for stage in Stage::ALL {
                assert_eq!(serde_name(&stage), stage.label());
                let back: Stage =
                    serde_json::from_value(serde_json::to_value(stage).unwrap()).unwrap();
                assert_eq!(back, stage);
            }
            let labels: HashSet<_> = Stage::ALL.into_iter().map(Stage::label).collect();
            assert_eq!(labels.len(), Stage::ALL.len());
        }

        #[test]
        fn every_outcome_serializes_as_its_label_and_round_trips() {
            for outcome in Outcome::ALL {
                assert_eq!(serde_name(&outcome), outcome.label());
                let back: Outcome =
                    serde_json::from_value(serde_json::to_value(outcome).unwrap()).unwrap();
                assert_eq!(back, outcome);
            }
        }

        #[test]
        fn every_claim_refusal_round_trips_through_serde() {
            for refusal in ClaimRefusal::ALL {
                let back: ClaimRefusal =
                    serde_json::from_value(serde_json::to_value(refusal).unwrap()).unwrap();
                assert_eq!(back, refusal);
            }
        }

        #[test]
        fn every_claim_refusal_serializes_as_its_label() {
            for refusal in ClaimRefusal::ALL {
                assert_eq!(serde_name(&refusal), refusal.label());
            }
        }
    }
}

mod civil_time {
    use super::*;

    const DAY: i128 = 86_400 * 1_000_000_000;

    fn date(year: i32, month: u8, day: u8) -> Result<CivilDateTime, TimeError> {
        CivilDateTime::new(year, month, day, 0, 0, 0, 0)
    }

    fn nanos(year: i32, month: u8, day: u8) -> i128 {
        date(year, month, day).unwrap().utc_nanos()
    }

    #[test]
    fn leap_days_follow_the_proleptic_gregorian_rule_on_every_era() {
        for (year, leap) in [
            (2000, true),
            (1900, false),
            (2024, true),
            (2023, false),
            (0, true),
            (-4, true),
            (-1, false),
            (-100, false),
            (-400, true),
            (-2000, true),
            (i32::MIN, true),
            (i32::MAX, false),
        ] {
            assert_eq!(date(year, 2, 29).is_ok(), leap, "{year}-02-29");
            let length = (nanos(year, 3, 1) - nanos(year, 2, 28)) / DAY;
            assert_eq!(length, if leap { 2 } else { 1 }, "{year}: Feb 28 to Mar 1");
        }
    }

    #[test]
    fn the_epoch_and_the_days_around_it_are_exact() {
        assert_eq!(nanos(1970, 1, 1), 0);
        assert_eq!(nanos(1970, 1, 2), DAY);
        assert_eq!(nanos(1969, 12, 31), -DAY);
        let last_nano = CivilDateTime::new(1969, 12, 31, 23, 59, 59, 999_999_999).unwrap();
        assert_eq!(
            last_nano.utc_nanos(),
            -1,
            "a pre-1970 time is negative, not shifted a day"
        );
        assert_eq!(nanos(2000, 3, 1), 951_868_800 * 1_000_000_000);
        assert_eq!(nanos(1900, 1, 1), -2_208_988_800 * 1_000_000_000);
        assert_eq!(nanos(0, 1, 1), -62_167_219_200 * 1_000_000_000);
    }

    #[test]
    fn consecutive_days_are_one_day_apart_across_era_boundaries() {
        for (year, month, day, next) in [
            (-1, 12, 31, (0, 1, 1)),
            (-401, 12, 31, (-400, 1, 1)),
            (1999, 12, 31, (2000, 1, 1)),
            (i32::MIN, 1, 1, (i32::MIN, 1, 2)),
            (i32::MAX, 12, 30, (i32::MAX, 12, 31)),
        ] {
            assert_eq!(
                nanos(next.0, next.1, next.2) - nanos(year, month, day),
                DAY,
                "{year}-{month}-{day}"
            );
        }
        assert!(nanos(i32::MIN, 1, 1) < nanos(-1, 1, 1));
        assert!(nanos(i32::MAX, 12, 31) > nanos(9999, 12, 31));
    }

    #[test]
    fn a_clock_reading_past_its_range_is_refused() {
        let refused = Err(TimeError::CivilDateTimeOutOfRange);
        assert_eq!(
            CivilDateTime::new(2024, 6, 30, 23, 59, 60, 0),
            refused,
            "no leap second"
        );
        assert_eq!(
            CivilDateTime::new(2024, 6, 30, 23, 59, 59, 1_000_000_000),
            refused
        );
        assert_eq!(CivilDateTime::new(2024, 6, 30, 24, 0, 0, 0), refused);
        assert_eq!(CivilDateTime::new(2024, 6, 30, 0, 60, 0, 0), refused);
        assert_eq!(CivilDateTime::new(2024, 0, 1, 0, 0, 0, 0), refused);
        assert_eq!(CivilDateTime::new(2024, 13, 1, 0, 0, 0, 0), refused);
        assert_eq!(CivilDateTime::new(2024, 4, 31, 0, 0, 0, 0), refused);
        assert_eq!(CivilDateTime::new(2024, 1, 0, 0, 0, 0, 0), refused);
        assert!(CivilDateTime::new(2024, 6, 30, 23, 59, 59, 999_999_999).is_ok());
    }

    #[test]
    fn a_decoded_civil_time_is_validated_like_a_constructed_one() {
        let leap =
            r#"{"year":-100,"month":2,"day":29,"hour":0,"minute":0,"second":0,"nanosecond":0}"#;
        assert!(serde_json::from_str::<CivilDateTime>(leap).is_err());
        let valid =
            r#"{"year":-400,"month":2,"day":29,"hour":0,"minute":0,"second":0,"nanosecond":0}"#;
        assert_eq!(
            serde_json::from_str::<CivilDateTime>(valid).unwrap(),
            date(-400, 2, 29).unwrap()
        );
    }

    fn quote() -> Span {
        Span::new(0, 4).unwrap()
    }

    #[test]
    fn an_absolute_year_past_the_last_representable_year_is_unsupported() {
        let last = date(i32::MAX, 12, 31).unwrap();
        let year = TimeExpression::absolute(TimePoint::Civil(last), TimePrecision::Year, quote());
        assert!(
            !matches!(resolve_absolute(&year), EventTime::Resolved { .. }),
            "a year whose end is past i32 never resolves to a wrong interval"
        );
        let first = date(i32::MIN, 1, 1).unwrap();
        let day = TimeExpression::absolute(TimePoint::Civil(first), TimePrecision::Day, quote());
        assert!(
            matches!(resolve_absolute(&day), EventTime::Resolved { .. }),
            "the first day has an end"
        );
    }

    #[test]
    fn a_relative_shift_past_the_representable_years_never_resolves() {
        let expression = TimeExpression::relative(
            RelativeAnchor::CreatedAt,
            i32::MAX,
            TimeUnit::Year,
            Alignment::None,
            Direction::Future,
            TimeExtent::Point,
            false,
            quote(),
        )
        .unwrap();
        for created in [
            SourceTime::Civil {
                dt: CivilDateTime::new(2024, 6, 1, 12, 0, 0, 0).unwrap(),
                precision: TimePrecision::Minute,
            },
            SourceTime::Instant {
                nanos: nanos(i32::MAX, 6, 1),
                precision: TimePrecision::Minute,
                zone: Some(ZoneOffset::UTC),
            },
        ] {
            let resolved = resolve(&expression, &created, None);
            assert!(
                !matches!(resolved, EventTime::Resolved { .. }),
                "{created:?} + {} years resolved to {resolved:?}",
                i32::MAX
            );
        }
        let past = TimeExpression::relative(
            RelativeAnchor::CreatedAt,
            i32::MAX,
            TimeUnit::Day,
            Alignment::None,
            Direction::Past,
            TimeExtent::Point,
            false,
            quote(),
        )
        .unwrap();
        let early = SourceTime::Instant {
            nanos: nanos(i32::MIN, 1, 2),
            precision: TimePrecision::Minute,
            zone: Some(ZoneOffset::UTC),
        };
        assert!(!matches!(
            resolve(&past, &early, None),
            EventTime::Resolved { .. }
        ));
    }
}
