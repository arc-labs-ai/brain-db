use std::{cell::Cell, time::SystemTime};

use brain_protocol::envelope::ServerRequestId;

#[derive(Clone, Copy)]
pub struct BootNonce(u32);

impl BootNonce {
    pub fn from_clock() -> Self {
        let nanos = match SystemTime::now().duration_since(SystemTime::UNIX_EPOCH) {
            Ok(elapsed) => elapsed.as_nanos(),
            Err(before_epoch) => 0u128.wrapping_sub(before_epoch.duration().as_nanos()),
        };
        Self(nanos as u32 ^ (std::process::id() << 16))
    }

    fn pack(self, shard: u16, sequence: u128) -> ServerRequestId {
        ServerRequestId((u128::from(self.0) << 96) | (u128::from(shard) << 80) | sequence)
    }

    pub fn refused(self, connection: u64, counter: u32) -> ServerRequestId {
        let connection = connection & 0xFFFF_FFFF_FFFF;
        self.pack(
            u16::MAX,
            (u128::from(connection) << 32) | u128::from(counter),
        )
    }
}

pub struct ShardRequestIds {
    boot: BootNonce,
    shard: u16,
    next: Cell<u64>,
}

impl ShardRequestIds {
    pub fn new(boot: BootNonce, shard: u16) -> Self {
        Self {
            boot,
            shard,
            next: Cell::new(1),
        }
    }

    pub fn next(&self) -> ServerRequestId {
        let next = self.next.get();
        self.next.set(
            next.checked_add(1)
                .expect("shard request sequence exhausted"),
        );
        self.boot.pack(self.shard, u128::from(next))
    }
}
