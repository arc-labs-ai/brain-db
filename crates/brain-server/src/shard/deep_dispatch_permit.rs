//! A shard's dispatch permits are a resource each admitted request holds
//! until it ends, however it ends. This module proves, beside
//! `admit_and_spawn`:
//!
//! - a request that completes returns its permit, so a shard with one permit
//!   serves the next request (calibration of the probe below);
//! - a panicking request returns its permit and the same shard serves the
//!   next request;
//! - a blocking job's panic reaches the request caller as InternalError;
//! - a request dropped before it completes (its executor shut down under it)
//!   returns its permit.
//!
//! Every case keeps a sender of the permit channel alive outside the request,
//! as the shard's receive loop does: with every sender gone the channel
//! disconnects and admission stops waiting at all, which would hide a leak.
//! The dropped-request case keeps a wake source alive because the executor discards detached requests that can never be woken.

use std::cell::Cell;
use std::future::Future;
use std::process::Command;
use std::rc::Rc;
use std::time::Duration;

use brain_ops::{ErrorCode, OpError};

use super::{admit_and_spawn, contain_request, dispatch_permit_channel, dispatch_reply};

const SERVED_WITHIN: Duration = Duration::from_secs(2);

/// Whether the current shard executor admits and runs one more request.
async fn next_request_is_served(
    permit_rx: &flume::Receiver<()>,
    permit_tx: &flume::Sender<()>,
) -> bool {
    let (ran_tx, ran_rx) = flume::bounded(1);
    glommio::timer::timeout(SERVED_WITHIN, async {
        admit_and_spawn(permit_rx.clone(), permit_tx.clone(), move || async move {
            ran_tx.try_send(()).expect("the probe is waiting");
        })
        .await;
        ran_rx.recv_async().await.expect("the request ran");
        Ok::<(), glommio::GlommioError<()>>(())
    })
    .await
    .is_ok()
}

#[test]
fn a_completed_request_returns_its_dispatch_permit() {
    let (permit_tx, permit_rx) = dispatch_permit_channel(1);
    assert!(glommio::LocalExecutor::default().run(next_request_is_served(&permit_rx, &permit_tx)));
    assert_eq!(
        permit_rx.len(),
        1,
        "the completed request returned its permit"
    );
    assert!(
        glommio::LocalExecutor::default().run(next_request_is_served(&permit_rx, &permit_tx)),
        "a shard with one permit serves request after request"
    );
}

#[test]
fn a_panicking_request_returns_its_dispatch_permit() {
    let (permit_tx, permit_rx) = dispatch_permit_channel(1);
    let executor = glommio::LocalExecutor::default();
    let served = executor.run(async {
        let (started_tx, started_rx) = flume::bounded(1);
        admit_and_spawn(permit_rx.clone(), permit_tx.clone(), move || async move {
            started_tx.try_send(()).expect("the probe is waiting");
            panic!("the shard request faults");
        })
        .await;
        glommio::timer::timeout(SERVED_WITHIN, async {
            started_rx.recv_async().await.expect("the request started");
            Ok::<(), glommio::GlommioError<()>>(())
        })
        .await
        .expect("the request started within the deadline");
        assert_eq!(
            permit_rx.len(),
            1,
            "the request returned its permit as it unwound"
        );
        next_request_is_served(&permit_rx, &permit_tx).await
    });
    assert!(
        served,
        "the next request is admitted after a request panicked"
    );
}

#[test]
fn a_request_whose_blocking_job_panics_answers_internal_and_the_shard_serves_on() {
    const CHILD_CASE: &str = "BRAIN_SERVER_REQUEST_PANIC_CHILD_CASE";
    const CASE: &str = concat!(
        module_path!(),
        "::a_request_whose_blocking_job_panics_answers_internal_and_the_shard_serves_on"
    );
    const MESSAGE: &str = "blocking job faults";

    if std::env::var(CHILD_CASE).is_ok_and(|case| case == CASE) {
        brain_core::abort_on_uncontained_panics();
        let (permit_tx, permit_rx) = dispatch_permit_channel(1);
        glommio::LocalExecutor::default().run(async {
            assert_internal_reply(&permit_rx, &permit_tx, async {
                brain_ops::dispatch::blocking_storage::<()>(|| panic!("{MESSAGE}")).await;
                Ok(())
            })
            .await;
            // A resumed unwind skips the panic hook. A fresh panic also has
            // to survive with the abort hook enabled.
            assert_internal_reply(&permit_rx, &permit_tx, async {
                panic!("the request itself faults");
            })
            .await;
        });
        return;
    }

    let test = CASE.split_once("::").expect("the test has a crate path").1;
    let output = Command::new(std::env::current_exe().expect("the test binary's path"))
        .args([test, "--exact", "--nocapture", "--test-threads=1"])
        .env(CHILD_CASE, CASE)
        .output()
        .expect("the child test process starts");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{}\n{stderr}", output.status);
    assert_eq!(stderr.matches(MESSAGE).count(), 1, "{stderr}");
}

async fn assert_internal_reply(
    permit_rx: &flume::Receiver<()>,
    permit_tx: &flume::Sender<()>,
    work: impl Future<Output = Result<(), OpError>> + 'static,
) {
    let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
    let error = glommio::timer::timeout(SERVED_WITHIN, async {
        admit_and_spawn(permit_rx.clone(), permit_tx.clone(), move || {
            dispatch_reply(reply_tx, false, "test", contain_request("test", work))
        })
        .await;
        let reply = reply_rx.await.expect("the request sent a reply");
        Ok::<_, glommio::GlommioError<()>>(reply.expect_err("the request failed"))
    })
    .await
    .expect("the reply arrived within the deadline");
    assert_eq!(error.error_code(), ErrorCode::InternalError);
    assert_eq!(
        permit_rx.len(),
        1,
        "the panicking request returned its permit"
    );
    assert!(next_request_is_served(permit_rx, permit_tx).await);
}

#[test]
fn a_request_dropped_before_completion_returns_its_dispatch_permit() {
    let (permit_tx, permit_rx) = dispatch_permit_channel(1);
    let started = Rc::new(Cell::new(false));
    let (hold_tx, hold_rx) = flume::bounded::<()>(1);
    let executor = glommio::LocalExecutor::default();
    {
        let (permit_rx, permit_tx) = (permit_rx.clone(), permit_tx.clone());
        let request_started = Rc::clone(&started);
        let started = Rc::clone(&started);
        executor.run(async move {
            admit_and_spawn(permit_rx, permit_tx, move || async move {
                request_started.set(true);
                hold_rx.recv_async().await.expect("hold sender stays live");
            })
            .await;
            while !started.get() {
                glommio::executor().yield_now().await;
            }
        });
    }
    assert!(started.get(), "the request started and holds its permit");
    assert_eq!(permit_rx.len(), 0, "a running request holds its permit");
    drop(executor);
    drop(hold_tx);
    assert_eq!(
        permit_rx.len(),
        1,
        "the request dropped with its executor returned its permit"
    );
    assert!(
        glommio::LocalExecutor::default().run(next_request_is_served(&permit_rx, &permit_tx)),
        "the next request is admitted after a request was dropped"
    );
}
