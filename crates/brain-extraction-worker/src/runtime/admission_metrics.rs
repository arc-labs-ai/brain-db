use std::fs::{File, OpenOptions};
use std::io;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

const BOUNDS_US: [u64; 8] = [
    1_000, 5_000, 25_000, 100_000, 500_000, 1_000_000, 5_000_000, 30_000_000,
];
const WORDS: usize = 4 + BOUNDS_US.len();
const BYTES: usize = WORDS * 8;

pub struct AdmissionMetrics {
    file: File,
    words: Mutex<[u64; WORDS]>,
}

impl AdmissionMetrics {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .mode(0o600)
            .custom_flags(libc::O_NOFOLLOW)
            .open(path)?;
        let mut words = [0; WORDS];
        if file.metadata()?.len() == BYTES as u64 {
            let mut bytes = [0; BYTES];
            file.read_exact_at(&mut bytes, 0)?;
            for (word, bytes) in words.iter_mut().zip(bytes.as_chunks::<8>().0) {
                *word = u64::from_le_bytes(*bytes);
            }
        } else {
            file.set_len(BYTES as u64)?;
        }
        words[0] = 0;
        let metrics = Self {
            file,
            words: Mutex::new(words),
        };
        metrics.publish(&words)?;
        Ok(metrics)
    }

    fn lock(&self) -> MutexGuard<'_, [u64; WORDS]> {
        self.words
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn publish(&self, words: &[u64; WORDS]) -> io::Result<()> {
        let mut bytes = [0; BYTES];
        for (word, bytes) in words.iter().zip(bytes.as_chunks_mut::<8>().0) {
            bytes.copy_from_slice(&word.to_le_bytes());
        }
        self.file.write_all_at(&bytes, 0)
    }

    fn update(&self, write: impl FnOnce(&mut [u64; WORDS])) {
        let mut words = self.lock();
        write(&mut words);
        if let Err(error) = self.publish(&words) {
            tracing::debug!(%error, "extraction admission metrics unavailable");
        }
    }

    pub fn refused(&self) {
        self.update(|words| words[1] = words[1].saturating_add(1));
    }

    pub fn start(&self, windows: usize, waited: Duration) -> InFlight<'_> {
        let windows = windows as u64;
        let micros = u64::try_from(waited.as_micros()).unwrap_or(u64::MAX);
        self.update(|words| {
            words[0] += windows;
            words[2] = words[2].saturating_add(windows);
            words[3] = words[3].saturating_add(micros.saturating_mul(windows));
            for (index, bound) in BOUNDS_US.into_iter().enumerate() {
                if micros <= bound {
                    words[4 + index] = words[4 + index].saturating_add(windows);
                }
            }
        });
        InFlight {
            metrics: self,
            windows,
        }
    }
}

pub struct InFlight<'a> {
    metrics: &'a AdmissionMetrics,
    windows: u64,
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.metrics.update(|words| words[0] -= self.windows);
    }
}
