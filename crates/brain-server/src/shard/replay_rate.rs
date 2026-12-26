//! The replay throughput a shard's boots measured, kept across restarts.
//!
//! One file at the shard root, rewritten on every boot that read log bytes:
//! write a temporary file, fsync it, rename it over the old one, then fsync the
//! directory. The body is the rate's parts and a BLAKE3 digest of them. A file
//! that is missing, fails its digest or does not parse holds no measurement,
//! and the boot's own measurement starts the record afresh.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

use brain_core::bounds::{ReplayRate, ReplayRateParts};

const REPLAY_RATE_FILE: &str = "replay-rate";
const REPLAY_RATE_STAGING_FILE: &str = "replay-rate.tmp";

/// Folds this boot's replay into the shard's record and persists the result.
///
/// `scanned_bytes` is the log recovery read and `elapsed` the wall time it
/// took. Returns the rate in force for this process: the record with this boot
/// folded in, or the record alone when this boot read nothing. A failure to
/// persist keeps the in-memory rate and is returned beside it, so the shard
/// still checkpoints by it.
pub fn record_boot(
    shard_root: &Path,
    scanned_bytes: u64,
    elapsed: Duration,
) -> (Option<ReplayRate>, io::Result<()>) {
    let earlier = load(shard_root);
    let rate = match earlier {
        Some(rate) => Some(rate.with_sample(scanned_bytes, elapsed)),
        None => ReplayRate::measured(scanned_bytes, elapsed),
    };
    let persisted = match rate {
        Some(rate) if Some(rate) != earlier => store(shard_root, &rate),
        _ => Ok(()),
    };
    (rate, persisted)
}

fn load(shard_root: &Path) -> Option<ReplayRate> {
    let text = fs::read_to_string(shard_root.join(REPLAY_RATE_FILE)).ok()?;
    let (body, digest) = text.trim_end().rsplit_once(' ')?;
    if blake3::hash(body.as_bytes()).to_hex().as_str() != digest {
        return None;
    }
    let mut fields = body.split(' ');
    let samples = fields.next()?.parse().ok()?;
    let mut float = || {
        u64::from_str_radix(fields.next()?, 16)
            .ok()
            .map(f64::from_bits)
    };
    let parts = ReplayRateParts {
        samples,
        seconds: float()?,
        mean: float()?,
        weighted_square_deviation: float()?,
        slowest: float()?,
    };
    ReplayRate::from_parts(parts)
}

fn store(shard_root: &Path, rate: &ReplayRate) -> io::Result<()> {
    let parts = rate.parts();
    let body = format!(
        "{} {:016x} {:016x} {:016x} {:016x}",
        parts.samples,
        parts.seconds.to_bits(),
        parts.mean.to_bits(),
        parts.weighted_square_deviation.to_bits(),
        parts.slowest.to_bits(),
    );
    let digest = blake3::hash(body.as_bytes());
    let staging: PathBuf = shard_root.join(REPLAY_RATE_STAGING_FILE);
    {
        let mut file = File::create(&staging)?;
        writeln!(file, "{body} {}", digest.to_hex())?;
        file.sync_all()?;
    }
    fs::rename(&staging, shard_root.join(REPLAY_RATE_FILE))?;
    File::open(shard_root)?.sync_all()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_boot_measurement_survives_a_restart_and_folds_into_the_next() {
        let dir = tempfile::tempdir().unwrap();
        let (first, persisted) = record_boot(dir.path(), 4_000, Duration::from_secs(1));
        persisted.unwrap();
        assert_eq!(load(dir.path()), first);

        let (second, persisted) = record_boot(dir.path(), 2_000, Duration::from_secs(3));
        persisted.unwrap();
        let second = second.unwrap();
        assert_eq!(second.samples(), 2);
        assert_eq!(load(dir.path()), Some(second));

        let (unchanged, persisted) = record_boot(dir.path(), 0, Duration::from_secs(1));
        persisted.unwrap();
        assert_eq!(
            unchanged,
            Some(second),
            "a boot that read nothing adds no sample"
        );
    }

    #[test]
    fn a_corrupted_record_holds_no_measurement() {
        let dir = tempfile::tempdir().unwrap();
        record_boot(dir.path(), 4_000, Duration::from_secs(1))
            .1
            .unwrap();
        let path = dir.path().join(REPLAY_RATE_FILE);
        let text = fs::read_to_string(&path).unwrap();
        fs::write(&path, text.replacen('1', "2", 1)).unwrap();
        assert_eq!(load(dir.path()), None);

        let (fresh, _) = record_boot(dir.path(), 9_000, Duration::from_secs(1));
        assert_eq!(
            fresh.unwrap().samples(),
            1,
            "the boot starts the record afresh"
        );
    }
}
