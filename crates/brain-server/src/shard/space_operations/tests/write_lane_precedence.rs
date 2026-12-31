//! Which of a space's lane jobs start ahead of a background job waiting on
//! the lane: a client write does, so it waits behind at most one background
//! job however many queue; a space delete never does, so it runs behind
//! every job admitted before it.

use std::cell::RefCell;
use std::time::Instant;

use futures_lite::future::block_on;

use super::super::derivation::HintClear;
use super::super::encode::ContentHitWrite;
use super::super::registry::{
    JobSeat, RegistryMetrics, ResidencySignal, SeatRequest, SeatTicket, WriteLane,
};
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

/// Answer every job in a started group unrun and name each, in group order.
fn answer_unrun(job: LaneJob) -> Vec<&'static str> {
    match job {
        LaneJob::Write(group) => group
            .into_writes()
            .into_iter()
            .map(|write| {
                let kind = match &write {
                    SlotWrite::ClearHint(..) => "derivation",
                    _ => "client write",
                };
                write.refuse(OpError::Internal("not run".into()));
                kind
            })
            .collect(),
        other => {
            let kind = match &other {
                LaneJob::Retire(_) => "space delete",
                _ => "rebuild",
            };
            other.refuse(OpError::Internal("not run".into()));
            vec![kind]
        }
    }
}

/// The kind of each job the lane started, in start order.
fn drain(lane: &WriteLane<LaneJob>, hold: Duration) -> Vec<&'static str> {
    let started = RefCell::new(Vec::new());
    block_on(lane.drive(|job: LaneJob| {
        started.borrow_mut().extend(answer_unrun(job));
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

/// What a lane did with a job, in the order it happened.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LaneEvent {
    AdmittedClient,
    AdmittedBackground,
    StartedClient,
    StartedBackground,
}

#[test]
fn a_client_write_waits_behind_at_most_one_background_job_while_background_jobs_queue() {
    let lane = measured_lane();
    let events = RefCell::new(Vec::new());
    let admit_client = |request: u8| {
        admit_foreground(&lane, client_write(request));
        events.borrow_mut().push(LaneEvent::AdmittedClient);
    };
    admit_background(&lane, derivation_job());
    events.borrow_mut().push(LaneEvent::AdmittedBackground);
    // A second derivation job queues for the background seat the first holds.
    let mut queued = match lane.request_background_seat() {
        Ok(SeatRequest::Queued(ticket)) => Some(ticket),
        Ok(SeatRequest::Seated(_)) => panic!("the first derivation job holds the seat"),
        Err(refusal) => panic!("the seat line refused a waiter: {refusal:?}"),
    };
    for request in 20..23 {
        admit_client(request);
    }
    let mut follow_up = Some(25);
    block_on(lane.drive(|job: LaneJob| {
        for kind in answer_unrun(job) {
            if kind == "derivation" {
                events.borrow_mut().push(LaneEvent::StartedBackground);
                // A client write arrives while the first derivation runs, so
                // a job follows it on the lane.
                if let Some(request) = follow_up.take() {
                    admit_client(request);
                }
            } else {
                events.borrow_mut().push(LaneEvent::StartedClient);
            }
        }
        // Once the first derivation is answered its seat passes to the
        // queued one, which is admitted with a client write behind it.
        if let Some(seat) = queued.as_mut().and_then(SeatTicket::try_take) {
            queued = None;
            let _admitted = lane
                .try_submit(derivation_job(), JobSeat::Background(seat), later())
                .unwrap();
            events.borrow_mut().push(LaneEvent::AdmittedBackground);
            admit_client(30);
        }
        async {}
    }));
    assert!(queued.is_none(), "the queued derivation job was admitted");
    assert!(lane.is_idle());

    let events = events.into_inner();
    let count = |wanted: LaneEvent| events.iter().filter(|&&event| event == wanted).count();
    assert_eq!(count(LaneEvent::StartedBackground), 2, "{events:?}");
    assert_eq!(
        count(LaneEvent::StartedClient),
        count(LaneEvent::AdmittedClient),
        "{events:?}"
    );
    assert_eq!(
        events.iter().find(|event| matches!(
            event,
            LaneEvent::StartedClient | LaneEvent::StartedBackground
        )),
        Some(&LaneEvent::StartedClient),
        "a client write starts before the derivation job admitted ahead of it: {events:?}"
    );
    assert_eq!(
        events.last(),
        Some(&LaneEvent::StartedBackground),
        "the client write admitted behind the second derivation job starts before it: {events:?}"
    );
    // Client writes start in admission order, so the k-th admission is the
    // k-th start.
    let admitted = events
        .iter()
        .enumerate()
        .filter(|(_, &event)| event == LaneEvent::AdmittedClient)
        .map(|(at, _)| at);
    let started = events
        .iter()
        .enumerate()
        .filter(|(_, &event)| event == LaneEvent::StartedClient)
        .map(|(at, _)| at);
    for (write, (admitted_at, started_at)) in admitted.zip(started).enumerate() {
        let ahead = events[admitted_at..started_at]
            .iter()
            .filter(|&&event| event == LaneEvent::StartedBackground)
            .count();
        assert!(
            ahead <= 1,
            "client write {write} waited behind {ahead} background jobs: {events:?}"
        );
    }
}
