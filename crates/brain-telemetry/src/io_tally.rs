use std::cell::Cell;

/// Logical encoded bytes moved by one operation.
#[derive(Default)]
pub struct IoTally {
    read: Cell<u64>,
    written: Cell<u64>,
}

impl IoTally {
    pub fn record_read(&self, bytes: usize) {
        self.read.set(self.read.get().saturating_add(bytes as u64));
    }

    pub fn record_write(&self, bytes: usize) {
        self.written
            .set(self.written.get().saturating_add(bytes as u64));
    }

    #[must_use]
    pub fn bytes_read(&self) -> u64 {
        self.read.get()
    }

    #[must_use]
    pub fn bytes_written(&self) -> u64 {
        self.written.get()
    }
}
