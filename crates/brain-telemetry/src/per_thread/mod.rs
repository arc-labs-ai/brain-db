/// Declares a process-lifetime slot table for a `Default + Send + Sync + 'static` slot type.
/// Each writing thread acquires a slot on first use and returns it on exit. Slot values
/// are cumulative across owners. Storage is bounded by peak concurrent writer threads.
/// Use `with` for writes and `fold` for read-only scrapes. With telemetry disabled,
/// `with` skips its closure and `fold` returns its initial accumulator.
#[cfg(feature = "enabled")]
#[macro_export]
macro_rules! per_thread {
    ($(#[$attr:meta])* $vis:vis static $name:ident: $slot:ty $(;)?) => {
        $(#[$attr])*
        $vis use self::$name::TABLE as $name;

        #[allow(non_snake_case)]
        mod $name {
            use super::*;
            use ::std::sync::{Mutex, MutexGuard};

            ::std::thread_local! {
                static SLOT: SlotGuard = TABLE.register();
            }

            struct SlotGuard(&'static $slot);

            impl Drop for SlotGuard {
                fn drop(&mut self) {
                    TABLE.lock().free.push(self.0);
                }
            }

            struct Registry {
                slots: Vec<&'static $slot>,
                free: Vec<&'static $slot>,
            }

            /// Registry of cumulative slots, acquired on first write by each thread.
            pub struct Table(Mutex<Registry>);

            /// The declaration's single registry, initialized without allocating.
            pub static TABLE: Table = Table(Mutex::new(Registry {
                slots: Vec::new(),
                free: Vec::new(),
            }));

            impl Table {
                fn lock(&self) -> MutexGuard<'_, Registry> {
                    self.0
                        .lock()
                        .unwrap_or_else(::std::sync::PoisonError::into_inner)
                }

                fn register(&self) -> SlotGuard {
                    let mut registry = self.lock();
                    if let Some(slot) = registry.free.pop() {
                        return SlotGuard(slot);
                    }
                    fn new_slot<T: Default + Send + Sync + 'static>() -> Box<T> {
                        Box::new(T::default())
                    }
                    let slot = new_slot::<$slot>();
                    // The free list can hold every slot without allocating on thread exit.
                    let slot_count = registry.slots.len() + 1;
                    registry.free.reserve(slot_count);
                    let slot: &'static $slot = Box::leak(slot);
                    registry.slots.push(slot);
                    SlotGuard(slot)
                }

                /// Runs a writer on this thread's slot. First use locks and may allocate.
                /// Skips writes during thread teardown after the slot guard has dropped.
                #[inline]
                pub fn with(&self, write: impl FnOnce(&$slot)) {
                    let _ = SLOT.try_with(|guard| write(guard.0));
                }

                /// Locks the registry and visits each slot once, including free slots.
                /// The callback must only read the slot and must not reenter the registry
                /// or wait for any writer thread to exit.
                pub fn fold<A>(&self, init: A, mut read: impl FnMut(A, &$slot) -> A) -> A {
                    self.lock()
                        .slots
                        .iter()
                        .fold(init, |acc, slot| read(acc, *slot))
                }
            }
        }
    };
}

/// Declares an inert slot table. Its methods skip both callbacks without allocating a slot.
#[cfg(not(feature = "enabled"))]
#[macro_export]
macro_rules! per_thread {
    ($(#[$attr:meta])* $vis:vis static $name:ident: $slot:ty $(;)?) => {
        $(#[$attr])*
        $vis use self::$name::TABLE as $name;

        #[allow(non_snake_case)]
        mod $name {
            #[allow(unused_imports)]
            use super::*;

            /// An empty table for this declaration.
            pub struct Table {
                _private: (),
            }

            /// The declaration's inert table, initialized without allocating.
            pub static TABLE: Table = {
                fn slot_bounds<T: Default + Send + Sync + 'static>() {}
                let _ = slot_bounds::<$slot>;
                Table { _private: () }
            };

            impl Table {

                /// Skips the callback without initializing a thread slot.
                #[inline(always)]
                pub fn with(&self, _: impl FnOnce(&$slot)) {}

                /// Returns the initial accumulator without visiting any slots.
                #[inline(always)]
                pub fn fold<A>(&self, init: A, _: impl FnMut(A, &$slot) -> A) -> A {
                    init
                }
            }
        }
    };
}

#[cfg(test)]
mod tests {
    use crate::LocalCounter;

    crate::per_thread!(static COUNTERS: LocalCounter);
    crate::per_thread!(static RECYCLED: LocalCounter);

    #[test]
    fn per_thread_slots_sum_across_threads() {
        for thread_count in [1, 2] {
            let live = std::sync::Barrier::new(thread_count);
            std::thread::scope(|scope| {
                let mut writers = Vec::with_capacity(thread_count);
                for _ in 0..thread_count {
                    writers.push(scope.spawn(|| {
                        let mut writes = 0;
                        COUNTERS.with(|slot| {
                            writes += 1;
                            slot.inc();
                        });
                        COUNTERS.with(|slot| {
                            writes += 1;
                            slot.add(2);
                        });
                        live.wait();
                        assert_eq!(writes, if crate::ENABLED { 2 } else { 0 });
                    }));
                }
                for writer in writers {
                    writer.join().unwrap();
                }
            });

            let (slots, sum) =
                COUNTERS.fold((0, 0), |(slots, sum), slot| (slots + 1, sum + slot.get()));
            let expected = if crate::ENABLED {
                (thread_count, 3 * (2 * thread_count - 1) as u64)
            } else {
                (0, 0)
            };
            assert_eq!((slots, sum), expected);
        }
    }

    #[test]
    fn exited_thread_slot_is_reused() {
        struct ExitSignal(std::sync::mpsc::Sender<()>);

        impl Drop for ExitSignal {
            fn drop(&mut self) {
                self.0.send(()).unwrap();
            }
        }

        let (ready, registered) = std::sync::mpsc::channel();
        let (release, wait_for_scrape) = std::sync::mpsc::channel();
        let (signal_exit, exiting) = std::sync::mpsc::channel();
        let first = std::thread::spawn(move || {
            let _exit = ExitSignal(signal_exit);
            RECYCLED.with(LocalCounter::inc);
            ready.send(()).unwrap();
            wait_for_scrape.recv().unwrap();
        });
        registered.recv().unwrap();
        if crate::ENABLED {
            let mut release = Some(release);
            let snapshot = RECYCLED.fold((0, 0), |(slots, sum), slot| {
                release.take().unwrap().send(()).unwrap();
                exiting.recv().unwrap();
                (slots + 1, sum + slot.get())
            });
            drop(release);
            assert_eq!(snapshot, (1, 1));
        } else {
            release.send(()).unwrap();
            exiting.recv().unwrap();
        }
        first.join().unwrap();

        let snapshot = || RECYCLED.fold((0, 0), |(slots, sum), slot| (slots + 1, sum + slot.get()));
        assert_eq!(snapshot(), if crate::ENABLED { (1, 1) } else { (0, 0) });
        for _ in 2..=100 {
            std::thread::spawn(|| RECYCLED.with(LocalCounter::inc))
                .join()
                .unwrap();
        }
        assert_eq!(snapshot(), if crate::ENABLED { (1, 100) } else { (0, 0) });
    }
}
