use std::time::Duration;

use super::*;

#[test]
fn deadline_and_cancel_interrupt_check() {
    fn assert_send<T: Send>() {}
    assert_send::<ExecutionContext<'static>>();

    let cancel = Arc::new(AtomicBool::new(false));
    let expired = QueryDeadline::new(Instant::now(), Arc::clone(&cancel));
    assert_eq!(
        expired.check(),
        Err(QueryInterrupted::Deadline(
            brain_core::deadline::DeadlineStage::Execute
        ))
    );

    let active = QueryDeadline::new(
        Instant::now() + Duration::from_secs(60),
        Arc::clone(&cancel),
    );
    assert_eq!(active.check(), Ok(()));
    cancel.store(true, Ordering::Relaxed);
    assert_eq!(active.check(), Err(QueryInterrupted::Cancelled));
}
