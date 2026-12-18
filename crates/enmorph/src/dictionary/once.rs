//! A cell of a value built on the first use

use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

use once_cell::race::OnceBox;

/// How often a thread checks whether the value is built while another thread builds it
const WAIT: Duration = Duration::from_micros(100);

/// A value that one thread of the process builds on the first use while the others wait for it.
/// The cell is a pointer with no busy state, unlike `OnceLock`: a fork during the build leaves no
/// child waiting for a thread it has not - the child builds the value itself
pub(crate) struct BuildOnce<T> {
    value: OnceBox<T>,
    /// The process whose thread builds the value; 0 - none
    builder: AtomicU32,
}

impl<T> Default for BuildOnce<T> {
    fn default() -> Self {
        BuildOnce {
            value: OnceBox::new(),
            builder: AtomicU32::new(0),
        }
    }
}

impl<T> BuildOnce<T> {
    /// The value, built by `build` in this thread if no thread of the process builds it
    pub(crate) fn get_or_build(&self, build: impl FnOnce() -> T) -> &T {
        if let Some(value) = self.value.get() {
            return value;
        }
        let process = process();
        loop {
            if let Some(value) = self.value.get() {
                return value;
            }
            // The build of another process - the parent before a fork - no thread here finishes
            let builder = self.builder.load(Ordering::Acquire);
            if builder != process
                && self
                    .builder
                    .compare_exchange(builder, process, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                break;
            }
            std::thread::sleep(WAIT);
        }
        let _release = Release(&self.builder);
        self.value.get_or_init(|| Box::new(build()))
    }
}

/// The number of the process; `std::process::id` panics on targets without processes (wasm32,
/// WASI), which have no fork either
fn process() -> u32 {
    if cfg!(unix) { std::process::id() } else { 1 }
}

/// Clears the mark of the builder, also when the build panics: the waiting threads would wait
/// forever otherwise
struct Release<'a>(&'a AtomicU32);

impl Drop for Release<'_> {
    fn drop(&mut self) {
        self.0.store(0, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Barrier;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn one_build_for_threads() {
        let cell = BuildOnce::default();
        let builds = AtomicUsize::new(0);
        let barrier = Barrier::new(16);
        std::thread::scope(|scope| {
            for _ in 0..16 {
                scope.spawn(|| {
                    barrier.wait();
                    let value = cell.get_or_build(|| {
                        builds.fetch_add(1, Ordering::Relaxed);
                        std::thread::sleep(Duration::from_millis(20));
                        42
                    });
                    assert_eq!(*value, 42);
                });
            }
        });
        assert_eq!(builds.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn builder_of_another_process() {
        // So the child of a fork during a build in the parent sees the cell
        let cell = BuildOnce::default();
        cell.builder
            .store(process().wrapping_add(1), Ordering::Relaxed);
        assert_eq!(*cell.get_or_build(|| 7), 7);
    }

    #[test]
    fn panic_in_the_build() {
        let cell = BuildOnce::default();
        let built = std::panic::catch_unwind(|| cell.get_or_build(|| panic!("build")));
        assert!(built.is_err());
        assert_eq!(*cell.get_or_build(|| 3), 3);
    }
}
