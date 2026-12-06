use std::cell::Cell;
use std::marker::PhantomData;

thread_local! {
    static INFERENCE_MODE_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Scoped guard that marks the current thread as running an inference-only
/// workload.
///
/// Backends can use this to enable more memory-efficient allocation behavior
/// during model loading and inference.
///
/// ```no_run
/// use candle_core::InferenceMode;
///
/// let _guard = InferenceMode::enter();
/// // inference-only / model loading code
/// ```
#[derive(Debug)]
pub struct InferenceMode {
    // A function pointer is neither Send nor Sync, which confines the guard
    // to the thread that created it. Dropping it elsewhere would leave that
    // thread's depth counter stuck, so the hazard is ruled out at compile
    // time instead of with a runtime flag.
    not_send: PhantomData<fn()>,
}

impl InferenceMode {
    /// Enters inference mode on the current thread and returns the guard.
    ///
    /// The mode stays active until the guard is dropped. Guards nest: the
    /// mode is enabled while at least one guard is alive on the thread.
    pub fn enter() -> Self {
        INFERENCE_MODE_DEPTH.with(|depth| depth.set(depth.get() + 1));
        Self {
            not_send: PhantomData,
        }
    }

    /// Returns true if at least one guard is alive on the current thread.
    pub fn is_enabled() -> bool {
        INFERENCE_MODE_DEPTH.with(|depth| depth.get() > 0)
    }

    /// Runs `f` with inference mode active on the current thread.
    pub fn with<T>(f: impl FnOnce() -> T) -> T {
        let _guard = Self::enter();
        f()
    }
}

impl Drop for InferenceMode {
    fn drop(&mut self) {
        INFERENCE_MODE_DEPTH.with(|depth| {
            let current = depth.get();
            debug_assert!(current > 0, "InferenceMode depth underflow");
            depth.set(current - 1);
        });
    }
}

#[cfg(test)]
mod tests {
    use super::InferenceMode;

    #[test]
    fn disabled_without_guard() {
        assert!(!InferenceMode::is_enabled());
    }

    #[test]
    fn enter_and_drop() {
        assert!(!InferenceMode::is_enabled());
        let guard = InferenceMode::enter();
        assert!(InferenceMode::is_enabled());
        drop(guard);
        assert!(!InferenceMode::is_enabled());
    }

    #[test]
    fn nested_guards() {
        let outer = InferenceMode::enter();
        let inner = InferenceMode::enter();
        assert!(InferenceMode::is_enabled());
        drop(inner);
        assert!(InferenceMode::is_enabled(), "outer guard still alive");
        drop(outer);
        assert!(!InferenceMode::is_enabled());
    }

    #[test]
    fn with_scope() {
        let value = InferenceMode::with(|| {
            assert!(InferenceMode::is_enabled());
            42
        });
        assert_eq!(value, 42);
        assert!(!InferenceMode::is_enabled());
    }

    #[test]
    fn thread_confined() {
        let guard = InferenceMode::enter();
        let handle = std::thread::spawn(|| InferenceMode::is_enabled());
        assert!(
            !handle.join().unwrap(),
            "other thread must not see the mode"
        );
        drop(guard);
        assert!(!InferenceMode::is_enabled(), "depth fully recovered");
    }

    #[test]
    fn depth_recovers_after_panic_in_with() {
        let result = std::panic::catch_unwind(|| {
            InferenceMode::with(|| panic!("simulated failure"));
        });
        assert!(result.is_err());
        assert!(!InferenceMode::is_enabled(), "guard dropped with the panic");
    }
}
