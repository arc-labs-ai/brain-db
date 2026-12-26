//! Panic containment for computations over untrusted input.
//!
//! [`contain`] silently turns a panic into a [`ContainedPanic`] with its site.
//! [`forward_panics`] reports a panic and returns its original payload so the
//! caller can resume unwinding. The innermost boundary decides how to report.
//! Once [`abort_on_uncontained_panics`] has run, a panic outside both boundaries
//! reports and ends the process.

use std::cell::Cell;
use std::fmt;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Once;

thread_local! {
    static CONTAINED_DEPTH: Cell<u32> = const { Cell::new(0) };
    static BOUNDARY_KIND: Cell<BoundaryKind> = const { Cell::new(BoundaryKind::Silent) };
    static LAST_SITE: Cell<Option<PanicSite>> = const { Cell::new(None) };
}

static ABORT_UNCONTAINED: AtomicBool = AtomicBool::new(false);
static HOOK: Once = Once::new();

/// The source location of a contained panic.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PanicSite {
    file: Box<str>,
    line: u32,
    column: u32,
}

impl PanicSite {
    #[must_use]
    pub fn file(&self) -> &str {
        &self.file
    }

    #[must_use]
    pub const fn line(&self) -> u32 {
        self.line
    }
}

impl fmt::Display for PanicSite {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}:{}", self.file, self.line, self.column)
    }
}

/// A panic that [`contain`] stopped at its boundary.
#[derive(Clone, Debug, Eq, PartialEq, thiserror::Error)]
#[error("contained panic at {}", .site.as_ref().map_or_else(|| "an unknown site".to_owned(), ToString::to_string))]
pub struct ContainedPanic {
    site: Option<PanicSite>,
}

impl ContainedPanic {
    #[must_use]
    pub const fn site(&self) -> Option<&PanicSite> {
        self.site.as_ref()
    }
}

/// Runs `work`, turning a panic inside it into a [`ContainedPanic`].
///
/// `work` must build its result only in values it owns: whatever it shares
/// with the caller is read, never left mid-update, because an unwind out of
/// `work` abandons it wherever the panic struck. The panic is not printed;
/// the caller reports the [`ContainedPanic`].
pub fn contain<T>(work: impl FnOnce() -> T) -> Result<T, ContainedPanic> {
    install_hook();
    let _scope = ContainedScope::enter(BoundaryKind::Silent);
    panic::catch_unwind(AssertUnwindSafe(work)).map_err(|payload| {
        let site = LAST_SITE.with(Cell::take);
        drop(payload);
        ContainedPanic { site }
    })
}

/// Runs `work`, reporting a panic and returning its original payload so the
/// caller can resume unwinding. The shared-state requirements of [`contain`]
/// also apply here.
pub fn forward_panics<T>(work: impl FnOnce() -> T) -> std::thread::Result<T> {
    install_hook();
    let _scope = ContainedScope::enter(BoundaryKind::Forward);
    panic::catch_unwind(AssertUnwindSafe(work))
}

/// Makes every panic outside a containment boundary report and abort the process.
/// The server binary calls this once, before it starts any thread.
pub fn abort_on_uncontained_panics() {
    ABORT_UNCONTAINED.store(true, Ordering::Release);
    install_hook();
}

fn install_hook() {
    HOOK.call_once(|| {
        let report = panic::take_hook();
        panic::set_hook(Box::new(move |info| {
            if CONTAINED_DEPTH.with(Cell::get) > 0 {
                match BOUNDARY_KIND.with(Cell::get) {
                    BoundaryKind::Silent => {
                        let site = info.location().map(|location| PanicSite {
                            file: location.file().into(),
                            line: location.line(),
                            column: location.column(),
                        });
                        LAST_SITE.with(|last| last.set(site));
                    }
                    BoundaryKind::Forward => report(info),
                }
                return;
            }
            report(info);
            if ABORT_UNCONTAINED.load(Ordering::Acquire) {
                std::process::abort();
            }
        }));
    });
}

#[derive(Clone, Copy)]
enum BoundaryKind {
    Silent,
    Forward,
}

/// Restores the enclosing panic boundary when the scope ends.
struct ContainedScope {
    previous_kind: BoundaryKind,
}

impl ContainedScope {
    fn enter(kind: BoundaryKind) -> Self {
        CONTAINED_DEPTH.with(|depth| depth.set(depth.get() + 1));
        Self {
            previous_kind: BOUNDARY_KIND.with(|current| current.replace(kind)),
        }
    }
}

impl Drop for ContainedScope {
    fn drop(&mut self) {
        BOUNDARY_KIND.with(|current| current.set(self.previous_kind));
        CONTAINED_DEPTH.with(|depth| depth.set(depth.get() - 1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn work_that_returns_is_passed_through() {
        assert_eq!(contain(|| 7), Ok(7));
    }

    #[test]
    fn a_panic_inside_the_boundary_ends_only_that_work_and_names_its_site() {
        let fault = contain(|| -> u32 { panic!("decoder fault") }).unwrap_err();
        let site = fault.site().expect("the site is recorded");
        assert!(site.file().ends_with("fault_containment.rs"), "{site}");
        assert!(site.line() > 0);
        assert_eq!(contain(|| 1), Ok(1), "the thread keeps serving");
        assert_eq!(CONTAINED_DEPTH.with(Cell::get), 0, "the scope is left");
    }

    #[test]
    fn a_nested_panic_is_stopped_at_the_innermost_boundary() {
        let outer = contain(|| {
            let inner = contain(|| -> u8 { panic!("inner") });
            assert!(inner.is_err());
            CONTAINED_DEPTH.with(Cell::get)
        });
        assert_eq!(outer, Ok(1));
    }

    #[test]
    fn forwarding_returns_the_original_payload_and_restores_the_boundary() {
        let (payload, depth, kind) = contain(|| {
            let result: std::thread::Result<()> = forward_panics(|| panic!("forwarded fault"));
            (
                result,
                CONTAINED_DEPTH.with(Cell::get),
                BOUNDARY_KIND.with(Cell::get),
            )
        })
        .unwrap();
        assert_eq!(
            payload.unwrap_err().downcast_ref::<&str>(),
            Some(&"forwarded fault")
        );
        assert_eq!(depth, 1);
        assert!(matches!(kind, BoundaryKind::Silent));
        assert_eq!(CONTAINED_DEPTH.with(Cell::get), 0);
        assert_eq!(forward_panics(|| 7).unwrap(), 7);
    }
}
