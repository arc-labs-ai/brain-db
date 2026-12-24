//! Which of a space's lane jobs may start ahead of a background job waiting
//! on the lane: a client write may, so it waits behind at most one
//! background job; a space delete never does, so it runs behind every job
//! admitted before it.

use std::cell::RefCell;
use std::time::Instant;

use futures_lite::future::block_on;

use super::super::derivation::HintClear;
use super::super::encode::ContentHitWrite;
use super::super::registry::{JobSeat, RegistryMetrics, ResidencySignal, SeatRequest, WriteLane};
use super::super::retire::RetireJob;
use super::*;

/// Callers the test lane lets wait for its background seat.
const SEAT_WAITERS: usize = 1;

/// How long each warm-up job holds the lane, so both classes have a
/// measured service time and a waiting background job yields at least one
/// turn.
const WARM_UP_SERVICE: Duration = Duration::from_millis(1);

fn lane() -> WriteLane<LaneJob> {
    WriteLane::new(
        Arc::new(RegistryMetrics::default()),
        NonZeroUsize::new(SEAT_WAITERS).unwrap(),
        Arc::new(ResidencySignal::default()),
    )
}

fn later() -> Instant {
    Instant::now() + Duration::from_secs(60)
}

/// A derivation job's lane write: the extractor clearing its work hint.
fn derivation_job() -> LaneJob {
    let (reply, _answer) = LaneReply::channel();
    let write = HintClear::of(brain_metadata::SpaceWork::Derivation).into_write(reply);
    LaneJob::Write(WriteGroup::of(write))
}

/// A client ENCODE's lane write.
fn client_write(request: u8) -> LaneJob {
    let identity = SpaceIdentity::new(
        brain_storage::NamespaceUuid::from_bytes([1; 16]),
        SpaceId(uuid::Uuid::from_bytes([2; 16])),
        uuid::Uuid::from_bytes([3; 16]),
    )
    .unwrap();
    let query = content_query(identity, NamespaceId(7), request, request, false);
    let (reply, _answer) = LaneReply::channel();
    LaneJob::Write(WriteGroup::of(
        ContentHitWrite::Query(query).into_write(reply),
    ))
}

fn space_delete() -> LaneJob {
    let (job, _answer) = RetireJob::waiting("space", RequestId::from([4; 16]));
    LaneJob::Retire(job)
}

fn admit_foreground(lane: &WriteLane<LaneJob>, job: LaneJob) {
    let _admitted = lane
        .try_submit(job, JobSeat::Foreground(None), later())
        .unwrap();
}

fn admit_background(lane: &WriteLane<LaneJob>, job: LaneJob) {
    let seat = match lane.request_background_seat() {
        Ok(SeatRequest::Seated(seat)) => seat,
        Ok(SeatRequest::Queued(_)) => panic!("the background seat was held"),
        Err(refusal) => panic!("the background seat was refused: {refusal:?}"),
    };
    let _admitted = lane
        .try_submit(job, JobSeat::Background(seat), later())
        .unwrap();
}

/// The kind of each job the lane started, in start order.
fn drain(lane: &WriteLane<LaneJob>, hold: Duration) -> Vec<&'static str> {
    let started = RefCell::new(Vec::new());
    block_on(lane.drive(|job: LaneJob| {
        let mut kinds = started.borrow_mut();
        match job {
            LaneJob::Write(group) => {
                for write in group.into_writes() {
                    kinds.push(match &write {
                        SlotWrite::ClearHint(..) => "derivation",
                        _ => "client write",
                    });
                    write.refuse(OpError::Internal("not run".into()));
                }
            }
            other => {
                kinds.push(match &other {
                    LaneJob::Retire(_) => "space delete",
                    _ => "rebuild",
                });
                other.refuse(OpError::Internal("not run".into()));
            }
        }
        std::thread::sleep(hold);
        async {}
    }));
    started.into_inner()
}

/// A lane that has served one job of each class, so a waiting background
/// job yields turns to later jobs that may precede it.
fn measured_lane() -> WriteLane<LaneJob> {
    let lane = lane();
    admit_foreground(&lane, client_write(10));
    assert_eq!(drain(&lane, WARM_UP_SERVICE), ["client write"]);
    admit_background(&lane, derivation_job());
    assert_eq!(drain(&lane, WARM_UP_SERVICE), ["derivation"]);
    lane
}

#[test]
fn a_client_write_admitted_behind_a_waiting_derivation_job_starts_before_it() {
    let lane = measured_lane();
    admit_background(&lane, derivation_job());
    admit_foreground(&lane, client_write(11));
    assert_eq!(
        drain(&lane, Duration::ZERO),
        ["client write", "derivation"],
        "a client write does not wait for a background job admitted before it"
    );
    assert!(lane.is_idle());
}

#[test]
fn a_space_delete_never_overtakes_a_waiting_background_job() {
    let lane = measured_lane();
    admit_background(&lane, derivation_job());
    admit_foreground(&lane, space_delete());
    admit_foreground(&lane, client_write(12));
    assert_eq!(
        drain(&lane, Duration::ZERO),
        ["derivation", "space delete", "client write"],
        "a space delete runs behind the background job admitted before it, \
         and the write behind the delete keeps its place"
    );
    assert!(lane.is_idle());
}
