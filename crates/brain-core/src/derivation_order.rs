//! Where a derivation, and each claim it writes, sits in its space's write
//! order.
//!
//! A derivation's place is its *origin*: the LSN of the write it derives from.
//! For an extracted memory that is the memory's ENCODE LSN, so two memories
//! keep the order their writes were accepted in whatever order their
//! derivations commit. A derivation's record LSN is commit history and never
//! orders anything.

use std::num::NonZeroU64;

/// The LSN of the write a derivation derives from. Never zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OriginKey(NonZeroU64);

impl OriginKey {
    /// The origin at write LSN `lsn`; `None` for zero, which names no write.
    #[must_use]
    pub const fn new(lsn: u64) -> Option<Self> {
        match NonZeroU64::new(lsn) {
            Some(lsn) => Some(Self(lsn)),
            None => None,
        }
    }

    #[must_use]
    pub const fn lsn(self) -> u64 {
        self.0.get()
    }

    /// The place of the derivation's `ordinal`-th claim.
    #[must_use]
    pub const fn claim(self, ordinal: u32) -> ClaimOrigin {
        ClaimOrigin {
            origin: self,
            ordinal,
        }
    }
}

/// The place of one claim: its derivation's origin, then the claim's ordinal
/// within that derivation. Claims compare by origin first, so every claim of
/// an earlier write precedes every claim of a later one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ClaimOrigin {
    origin: OriginKey,
    ordinal: u32,
}

impl ClaimOrigin {
    /// Bytes of [`Self::to_be_bytes`]: the origin LSN, then the ordinal.
    pub const ENCODED_LEN: usize = 12;

    #[must_use]
    pub const fn origin(self) -> OriginKey {
        self.origin
    }

    #[must_use]
    pub const fn ordinal(self) -> u32 {
        self.ordinal
    }

    /// Big-endian bytes whose byte order is the claims' order.
    #[must_use]
    pub fn to_be_bytes(self) -> [u8; Self::ENCODED_LEN] {
        let mut out = [0; Self::ENCODED_LEN];
        out[..8].copy_from_slice(&self.origin.lsn().to_be_bytes());
        out[8..].copy_from_slice(&self.ordinal.to_be_bytes());
        out
    }

    /// The claim place `bytes` encode; `None` when the origin LSN is zero.
    #[must_use]
    pub fn from_be_bytes(bytes: [u8; Self::ENCODED_LEN]) -> Option<Self> {
        let lsn = u64::from_be_bytes(bytes[..8].try_into().expect("eight bytes"));
        let ordinal = u32::from_be_bytes(bytes[8..].try_into().expect("four bytes"));
        OriginKey::new(lsn).map(|origin| origin.claim(ordinal))
    }
}

/// A derivation's place in write order and its own record time, fixed when
/// the derivation is prepared. The record time is never zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DerivationStamp {
    origin: OriginKey,
    at_unix_nanos: NonZeroU64,
}

impl DerivationStamp {
    /// The stamp of a derivation of `origin` recorded at `at_unix_nanos`;
    /// `None` for a zero record time.
    #[must_use]
    pub const fn new(origin: OriginKey, at_unix_nanos: u64) -> Option<Self> {
        match NonZeroU64::new(at_unix_nanos) {
            Some(at_unix_nanos) => Some(Self {
                origin,
                at_unix_nanos,
            }),
            None => None,
        }
    }

    #[must_use]
    pub const fn origin(self) -> OriginKey {
        self.origin
    }

    #[must_use]
    pub const fn at_unix_nanos(self) -> u64 {
        self.at_unix_nanos.get()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn claims_order_by_origin_before_ordinal() {
        let early = OriginKey::new(7).unwrap();
        let late = OriginKey::new(8).unwrap();
        assert!(early.claim(u32::MAX) < late.claim(0));
        assert!(early.claim(1) < early.claim(2));
    }

    #[test]
    fn claim_bytes_sort_like_claims_and_round_trip() {
        let claims = [
            OriginKey::new(1).unwrap().claim(9),
            OriginKey::new(256).unwrap().claim(0),
            OriginKey::new(256).unwrap().claim(1),
            OriginKey::new(u64::MAX).unwrap().claim(0),
        ];
        for pair in claims.windows(2) {
            assert!(pair[0].to_be_bytes() < pair[1].to_be_bytes());
        }
        for claim in claims {
            assert_eq!(ClaimOrigin::from_be_bytes(claim.to_be_bytes()), Some(claim));
        }
        assert_eq!(ClaimOrigin::from_be_bytes([0; 12]), None);
    }

    #[test]
    fn a_derivation_names_a_write_and_a_record_time() {
        assert_eq!(OriginKey::new(0), None);
        assert_eq!(DerivationStamp::new(OriginKey::new(3).unwrap(), 0), None);
        let stamp = DerivationStamp::new(OriginKey::new(3).unwrap(), 11).unwrap();
        assert_eq!((stamp.origin().lsn(), stamp.at_unix_nanos()), (3, 11));
    }
}
