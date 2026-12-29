//! A blocking job's panic under the server's process-wide panic hook.
//!
//! The server's `main` calls [`brain_core::abort_on_uncontained_panics`]
//! before it starts any thread, so every uncontained panic ends the process.
//! The pool promises that a job's panic re-raises where its result is
//! awaited. These tests prove which of the two wins on a lane thread.
//!
//! The hook is process-global and the failure it causes is an abort, so each
//! case runs in a child process: the test re-executes its own binary with
//! [`CHILD_CASE`] naming the case, and the parent judges the child's exit.

use std::future::Future;
use std::panic::{self, AssertUnwindSafe};
use std::process::{Command, Output};
use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use brain_blocking::{Blocking, Pool};
use brain_core::bounds::BlockingLanes;

/// The environment variable naming the case a child process runs.
const CHILD_CASE: &str = "BRAIN_BLOCKING_PANIC_HOOK_CASE";
/// Printed by a child that reached the end of its case.
const SURVIVED: &str = "child-case-survived";

struct Unpark(Thread);

impl Wake for Unpark {
    fn wake(self: Arc<Self>) {
        self.0.unpark();
    }
}

fn await_blocking<R>(mut future: Blocking<R>) -> R {
    let waker = Waker::from(Arc::new(Unpark(thread::current())));
    let mut cx = Context::from_waker(&waker);
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Poll::Ready(value) = std::pin::Pin::new(&mut future).poll(&mut cx) {
            return value;
        }
        assert!(Instant::now() < deadline, "the blocking job never finished");
        thread::park_timeout(Duration::from_millis(20));
    }
}

fn pool() -> Pool {
    Pool::new(BlockingLanes::for_machine(Some(2), 1), "blk-hook")
}

/// Whether this process is the child running `case`.
fn is_child(case: &str) -> bool {
    std::env::var(CHILD_CASE).is_ok_and(|running| running == case)
}

/// Re-run this test binary for exactly `test`, as the child running `case`.
fn run_child(case: &str, test: &str) -> Output {
    Command::new(std::env::current_exe().expect("the test binary's path"))
        .args([
            test,
            "--exact",
            "--include-ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(CHILD_CASE, case)
        .output()
        .expect("the child test process starts")
}

fn describe(output: &Output) -> String {
    format!(
        "status {:?}\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    )
}

#[cfg(unix)]
fn aborted(output: &Output) -> bool {
    use std::os::unix::process::ExitStatusExt;
    output.status.signal() == Some(libc::SIGABRT)
}

#[cfg(not(unix))]
fn aborted(output: &Output) -> bool {
    !output.status.success()
}

#[test]
fn a_job_that_panics_under_the_abort_hook_re_raises_where_it_is_awaited() {
    let case = "lane-panic";
    if is_child(case) {
        brain_core::abort_on_uncontained_panics();
        let pool = pool();
        let failed = panic::catch_unwind(AssertUnwindSafe(|| {
            await_blocking(pool.spawn(|| -> u8 { panic!("blocking job fault") }))
        }));
        assert!(failed.is_err(), "the job's panic re-raised at the awaiter");
        assert_eq!(
            await_blocking(pool.spawn(|| 7u8)),
            7,
            "the pool keeps serving"
        );
        println!("{SURVIVED}");
        return;
    }
    let output = run_child(
        case,
        "a_job_that_panics_under_the_abort_hook_re_raises_where_it_is_awaited",
    );
    assert!(
        !aborted(&output),
        "the lane's panic aborted the process: {}",
        describe(&output)
    );
    assert!(output.status.success(), "{}", describe(&output));
    assert!(
        String::from_utf8_lossy(&output.stdout).contains(SURVIVED),
        "{}",
        describe(&output)
    );
}

#[test]
fn a_contained_panic_inside_a_job_survives_the_abort_hook() {
    let case = "contained-panic";
    if is_child(case) {
        brain_core::abort_on_uncontained_panics();
        let pool = pool();
        let fault = await_blocking(
            pool.spawn(|| brain_core::contain(|| -> u8 { panic!("contained fault") })),
        );
        let fault = fault.expect_err("the contained panic is reported as a value");
        assert!(fault.site().is_some(), "the contained panic names its site");
        assert_eq!(await_blocking(pool.spawn(|| 7u8)), 7);
        println!("{SURVIVED}");
        return;
    }
    let output = run_child(
        case,
        "a_contained_panic_inside_a_job_survives_the_abort_hook",
    );
    assert!(output.status.success(), "{}", describe(&output));
    assert!(
        String::from_utf8_lossy(&output.stdout).contains(SURVIVED),
        "{}",
        describe(&output)
    );
}

#[test]
fn an_uncontained_panic_on_a_plain_thread_aborts_under_the_hook() {
    let case = "plain-thread-panic";
    if is_child(case) {
        brain_core::abort_on_uncontained_panics();
        let joined = thread::spawn(|| panic!("uncontained fault")).join();
        // Reached only if the hook let the unwind through.
        drop(joined);
        println!("{SURVIVED}");
        return;
    }
    let output = run_child(
        case,
        "an_uncontained_panic_on_a_plain_thread_aborts_under_the_hook",
    );
    assert!(
        aborted(&output),
        "the hook is in force in the child, so the lane case is meaningful: {}",
        describe(&output)
    );
    assert!(!String::from_utf8_lossy(&output.stdout).contains(SURVIVED));
}
