//! Panic containment for computations over untrusted input.
//!
//! A panic inside [`contain`] ends only that computation: the caller gets a
//! [`ContainedPanic`] naming where it happened and its thread keeps serving.
//! Once [`abort_on_uncontained_panics`] has run, a panic anywhere else still
//! reports and ends the process, so shared state is never left half-updated
//! by an unwind nobody catches.

use std::cell::Cell;
use std::fmt;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Once;

thread_local! {
    static CONTAINED_DEPTH: Cell<u32> = const { Cell::new(0) };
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
    let _scope = ContainedScope::enter();
    panic::catch_unwind(AssertUnwindSafe(work)).map_err(|payload| {
        drop(payload);
        ContainedPanic {
            site: LAST_SITE.with(Cell::take),
        }
    })
}

/// Makes every panic outside [`contain`] report and then abort the process.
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
                let site = info.location().map(|location| PanicSite {
                    file: location.file().into(),
                    line: location.line(),
                    column: location.column(),
                });
                LAST_SITE.with(|last| last.set(site));
                return;
            }
            report(info);
            if ABORT_UNCONTAINED.load(Ordering::Acquire) {
                std::process::abort();
            }
        }));
    });
}

/// Marks this thread as inside [`contain`] for as long as it lives, including
/// while a panic unwinds through it.
struct ContainedScope;

impl ContainedScope {
    fn enter() -> Self {
        CONTAINED_DEPTH.with(|depth| depth.set(depth.get() + 1));
        Self
    }
}

impl Drop for ContainedScope {
    fn drop(&mut self) {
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
}
