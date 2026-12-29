//! A completed keyed operation in the shard WAL.

use std::mem::size_of;

use super::super::{
    kinds::WalRecordKind,
    record::{Lsn, WalRecord, MAX_PAYLOAD},
};

type Id = [u8; 16];

// Three 128-bit IDs, the completion time, and the receipt byte length.
const FIXED_LEN: usize =
    size_of::<Id>() + size_of::<Id>() + size_of::<Id>() + size_of::<u64>() + size_of::<u32>();

#[derive(Debug, thiserror::Error)]
pub enum OperationReceiptPayloadError {
    #[error("receipt is empty")]
    Empty,
    #[error("operation receipt payload exceeds the WAL payload limit")]
    TooLarge,
    #[error("operation receipt payload is truncated")]
    Truncated,
    #[error("operation receipt payload has trailing bytes")]
    TrailingBytes,
    #[error("record kind {0:?} is not an operation receipt")]
    WrongKind(WalRecordKind),
    #[error("operation receipt has reserved flags {0}")]
    Flags(u8),
    #[error("operation receipt space differs from the WAL header")]
    SpaceMismatch,
}

#[derive(Debug, PartialEq, Eq)]
pub struct OperationReceiptPayload {
    namespace: Id,
    space: Id,
    key: Id,
    completed_at_unix_secs: u64,
    receipt: Vec<u8>,
}

impl OperationReceiptPayload {
    pub fn new(
        namespace: Id,
        space: Id,
        key: Id,
        completed_at_unix_secs: u64,
        receipt: Vec<u8>,
    ) -> Result<Self, OperationReceiptPayloadError> {
        if receipt.is_empty() {
            return Err(OperationReceiptPayloadError::Empty);
        }
        // MAX_PAYLOAD bounds the entire WAL body, including the fixed fields.
        if receipt.len() > MAX_PAYLOAD as usize - FIXED_LEN {
            return Err(OperationReceiptPayloadError::TooLarge);
        }
        Ok(Self {
            namespace,
            space,
            key,
            completed_at_unix_secs,
            receipt,
        })
    }

    pub fn namespace(&self) -> Id {
        self.namespace
    }

    pub fn space(&self) -> Id {
        self.space
    }

    pub fn key(&self) -> Id {
        self.key
    }

    pub fn completed_at_unix_secs(&self) -> u64 {
        self.completed_at_unix_secs
    }

    pub fn receipt(&self) -> &[u8] {
        &self.receipt
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(FIXED_LEN + self.receipt.len());
        bytes.extend_from_slice(&self.namespace);
        bytes.extend_from_slice(&self.space);
        bytes.extend_from_slice(&self.key);
        bytes.extend_from_slice(&self.completed_at_unix_secs.to_le_bytes());
        bytes.extend_from_slice(&(self.receipt.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&self.receipt);
        bytes
    }

    pub fn decode(bytes: &[u8]) -> Result<Self, OperationReceiptPayloadError> {
        use OperationReceiptPayloadError as Error;

        if bytes.len() > MAX_PAYLOAD as usize {
            return Err(Error::TooLarge);
        }
        let (namespace, bytes) = bytes.split_first_chunk().ok_or(Error::Truncated)?;
        let (space, bytes) = bytes.split_first_chunk().ok_or(Error::Truncated)?;
        let (key, bytes) = bytes.split_first_chunk().ok_or(Error::Truncated)?;
        let (completed_at, bytes) = bytes.split_first_chunk().ok_or(Error::Truncated)?;
        let (length, bytes) = bytes.split_first_chunk().ok_or(Error::Truncated)?;
        let receipt_len = u32::from_le_bytes(*length) as usize;
        let (receipt, trailing) = bytes
            .split_at_checked(receipt_len)
            .ok_or(Error::Truncated)?;
        if !trailing.is_empty() {
            return Err(Error::TrailingBytes);
        }
        Self::new(
            *namespace,
            *space,
            *key,
            u64::from_le_bytes(*completed_at),
            receipt.to_vec(),
        )
    }

    fn space_id_lo64(&self) -> u64 {
        u128::from_be_bytes(self.space) as u64
    }

    pub fn wal_record(&self, timestamp_ns: u64) -> WalRecord {
        WalRecord {
            lsn: Lsn::ZERO,
            kind: WalRecordKind::OperationReceipt,
            // The WAL format reserves every flag bit.
            flags: 0,
            timestamp_ns,
            space_id_lo64: self.space_id_lo64(),
            payload: self.encode(),
        }
    }

    pub fn from_wal_record(record: &WalRecord) -> Result<Self, OperationReceiptPayloadError> {
        use OperationReceiptPayloadError as Error;

        if record.kind != WalRecordKind::OperationReceipt {
            return Err(Error::WrongKind(record.kind));
        }
        if record.flags != 0 {
            return Err(Error::Flags(record.flags));
        }
        let payload = Self::decode(&record.payload)?;
        if record.space_id_lo64 != payload.space_id_lo64() {
            return Err(Error::SpaceMismatch);
        }
        Ok(payload)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn payload(receipt: Vec<u8>) -> Result<OperationReceiptPayload, OperationReceiptPayloadError> {
        // Distinct IDs reveal field swaps. The space ID has different high and low halves.
        OperationReceiptPayload::new(
            1u128.to_be_bytes(),
            (1u128 << u64::BITS).to_be_bytes(),
            2u128.to_be_bytes(),
            0,
            receipt,
        )
    }

    #[test]
    fn a_receipt_must_fill_its_declared_length_and_fit_the_wal_body() {
        use OperationReceiptPayloadError as Error;

        assert!(matches!(payload(Vec::new()), Err(Error::Empty)));
        let max_receipt = MAX_PAYLOAD as usize - FIXED_LEN;
        let bytes = payload(vec![0; max_receipt]).unwrap().encode();
        assert_eq!(bytes.len(), MAX_PAYLOAD as usize);
        assert!(matches!(
            payload(vec![0; max_receipt + 1]),
            Err(Error::TooLarge)
        ));

        // A single byte is the smallest valid opaque receipt.
        let mut bytes = payload(vec![0]).unwrap().encode();
        for end in 0..bytes.len() {
            assert!(matches!(
                OperationReceiptPayload::decode(&bytes[..end]),
                Err(Error::Truncated)
            ));
        }
        bytes.push(0);
        assert!(matches!(
            OperationReceiptPayload::decode(&bytes),
            Err(Error::TrailingBytes)
        ));
    }

    #[test]
    fn receipt_records_refuse_the_wrong_kind_flags_or_space() {
        use OperationReceiptPayloadError as Error;

        // A one-byte opaque receipt is valid at the storage boundary.
        let payload = payload(vec![0]).unwrap();
        let mut record = payload.wal_record(0);
        assert_eq!(record.space_id_lo64, 0);
        assert_eq!(
            OperationReceiptPayload::from_wal_record(&record).unwrap(),
            payload
        );

        record.space_id_lo64 = 1; // The high half is different from the low half.
        assert!(matches!(
            OperationReceiptPayload::from_wal_record(&record),
            Err(Error::SpaceMismatch)
        ));
        record.space_id_lo64 = 0;
        record.flags = 1; // The lowest flag bit is reserved.
        assert!(matches!(
            OperationReceiptPayload::from_wal_record(&record),
            Err(Error::Flags(1))
        ));
        record.flags = 0;
        record.kind = WalRecordKind::SpaceEncode;
        assert!(matches!(
            OperationReceiptPayload::from_wal_record(&record),
            Err(Error::WrongKind(WalRecordKind::SpaceEncode))
        ));
    }
}
