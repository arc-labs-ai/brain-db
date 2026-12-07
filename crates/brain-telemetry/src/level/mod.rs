use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicU8, Ordering};

/// Whether this build collects telemetry. Evaluated at compile time.
pub const ENABLED: bool = cfg!(feature = "enabled");

/// Runtime recording tier, ordered by the instrumentation it enables.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum Level {
    /// Enable counters.
    Counters = 0,
    /// Enable counters and stage timers.
    #[default]
    Timers = 1,
    /// Enable counters, stage timers, and detailed instrumentation.
    Detailed = 2,
}

/// An unrecognized level, retaining the rejected input for diagnostics.
#[derive(Debug, PartialEq, Eq)]
pub struct LevelParseError {
    value: Box<str>,
}

impl fmt::Display for LevelParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unknown telemetry level {:?}; expected counters, timers, or detailed",
            self.value
        )
    }
}

impl std::error::Error for LevelParseError {}

impl FromStr for Level {
    type Err = LevelParseError;

    /// Parses a lowercase tier name, allocating only to retain invalid input.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "counters" => Ok(Self::Counters),
            "timers" => Ok(Self::Timers),
            "detailed" => Ok(Self::Detailed),
            _ => Err(LevelParseError {
                value: value.into(),
            }),
        }
    }
}

/// The process recording tier was already installed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LevelAlreadyInstalled;

impl fmt::Display for LevelAlreadyInstalled {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("telemetry level already installed")
    }
}

impl std::error::Error for LevelAlreadyInstalled {}

struct InstalledLevel(AtomicU8);

impl InstalledLevel {
    const UNSET: u8 = u8::MAX;

    const fn new() -> Self {
        Self(AtomicU8::new(Self::UNSET))
    }

    fn install(&self, level: Level) -> Result<(), LevelAlreadyInstalled> {
        // The tier is independent of all other state.
        self.0
            .compare_exchange(
                Self::UNSET,
                level as u8,
                Ordering::Relaxed,
                Ordering::Relaxed,
            )
            .map(|_| ())
            .map_err(|_| LevelAlreadyInstalled)
    }

    #[cfg(feature = "enabled")]
    #[inline]
    fn get(&self) -> Level {
        match self.0.load(Ordering::Relaxed) {
            0 => Level::Counters,
            2 => Level::Detailed,
            _ => Level::Timers,
        }
    }

    #[cfg(not(feature = "enabled"))]
    #[inline(always)]
    fn get(&self) -> Level {
        Level::Counters
    }
}

static LEVEL: InstalledLevel = InstalledLevel::new();

/// Installs the configured tier once using one atomic compare-and-exchange.
///
/// Later calls return an error and preserve the installed value.
#[cfg_attr(feature = "enabled", inline)]
#[cfg_attr(not(feature = "enabled"), inline(always))]
pub fn install_level(level: Level) -> Result<(), LevelAlreadyInstalled> {
    LEVEL.install(level)
}

/// Returns the effective tier with one relaxed load when telemetry is enabled.
///
/// The enabled default is `Timers`. A disabled build always returns `Counters`.
#[cfg_attr(feature = "enabled", inline)]
#[cfg_attr(not(feature = "enabled"), inline(always))]
pub fn level() -> Level {
    LEVEL.get()
}

/// Checks whether the effective tier permits the requested instrumentation.
///
/// The check uses one relaxed load when enabled and a constant tier when disabled.
#[cfg_attr(feature = "enabled", inline)]
#[cfg_attr(not(feature = "enabled"), inline(always))]
pub fn at_least(required: Level) -> bool {
    level() as u8 >= required as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn level_parses_and_installs_once() {
        for (name, tier) in [
            ("counters", Level::Counters),
            ("timers", Level::Timers),
            ("detailed", Level::Detailed),
        ] {
            assert_eq!(name.parse(), Ok(tier));
        }
        let error = "verbose".parse::<Level>().unwrap_err();
        assert_eq!(
            error.to_string(),
            "unknown telemetry level \"verbose\"; expected counters, timers, or detailed"
        );

        let installed = InstalledLevel::new();
        let (initial, effective) = if cfg!(feature = "enabled") {
            (Level::Timers, Level::Detailed)
        } else {
            (Level::Counters, Level::Counters)
        };
        assert_eq!(installed.get(), initial);
        assert_eq!(installed.install(Level::Detailed), Ok(()));
        assert_eq!(installed.get(), effective);
        assert_eq!(
            installed.install(Level::Counters),
            Err(LevelAlreadyInstalled)
        );
        assert_eq!(installed.get(), effective);

        #[cfg(not(feature = "enabled"))]
        {
            assert_eq!(level(), Level::Counters);
            assert!(at_least(Level::Counters));
            assert!(!at_least(Level::Timers));
            assert!(!at_least(Level::Detailed));
        }
    }
}
