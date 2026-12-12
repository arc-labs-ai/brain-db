//! The destruction log: a destruction is a record before it is an absence.
//!
//! Erasure in Brain is crypto-shredding — destroy a subject's data key and
//! the payload is unrecoverable everywhere its ciphertext exists, backups
//! included. That guarantee has one way to fail: a keystore backup taken
//! *before* a destruction still carries the subject's wrapped data key, so
//! restoring it makes every pre-erasure snapshot decryptable again while the
//! signed receipt still asserts the destruction.
//!
//! This module is the record that closes it. Every destruction is appended to
//! a signed, hash-chained log and replicated to write-once storage under
//! separate custody before the wrapped key is destroyed; a keystore opens only
//! at or ahead of that log ([`crate::keystore`]).
//!
//! # Records, not a head
//!
//! The log replicates every record, not a periodically published head. A head
//! proves a chain was not rewritten; only the records let a keystore that is
//! behind the log be replayed *forward* — each missing record destroying the
//! wrapped key the backup carried — instead of merely being refused. A
//! head-only anchor makes a rollback detectable and leaves it effective.
//!
//! # What a record carries
//!
//! A destroyed key's identifier and the time, and nothing else. The log is a
//! durable identifier record about a person that no key reaches, so it must
//! hold nothing erasable: no payload, no name, no subject text. The record's
//! unit is **one key**, so an erasure that destroys a subject's data key in
//! three spaces plus its row-key wrappings is a run of records rather than
//! one, and a crash part-way through that run leaves the rest replayable.
//!
//! Records are ordered by `seq` alone. The timestamp is a stamp, never an
//! ordering: a chain that read its own order off a clock would reorder under
//! skew.

use aws_lc_rs::digest::{digest, SHA256};
use aws_lc_rs::signature::{Ed25519KeyPair, KeyPair, UnparsedPublicKey, ED25519};

use crate::keystore::KeyId;

/// A link in the chain: SHA-256 over a record's domain-separated encoding.
pub type ChainHash = [u8; 32];

/// The `prev` of the first record. A chain whose first record claims any other
/// predecessor is missing records.
pub const GENESIS: ChainHash = [0u8; 32];

/// Bytes in a record's canonical encoding.
pub const RECORD_LEN: usize = 80;

/// Bytes in an Ed25519 signature.
pub const SIGNATURE_LEN: usize = 64;

/// Bytes in a replicated record: the record followed by its signature.
pub const SIGNED_RECORD_LEN: usize = RECORD_LEN + SIGNATURE_LEN;

/// Bytes in the signing key's seed, and in its public half.
pub const SIGNING_SEED_LEN: usize = 32;

/// Prefixes every hashed and signed preimage, so a signature over a
/// destruction record can never be read as a signature over anything else
/// Brain signs.
const DOMAIN: &[u8] = b"brain/destruction-log/v1\0";

/// What can go wrong signing a record or verifying a chain.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LogError {
    /// The supplied signing seed or public key was not the right length.
    #[error("invalid destruction-log signing key: expected {SIGNING_SEED_LEN} raw bytes")]
    InvalidSigningKey,

    /// Signing failed.
    #[error("signing a destruction record failed")]
    SignFailed,

    /// A replicated record was not [`SIGNED_RECORD_LEN`] bytes, or named an
    /// impossible position.
    #[error("malformed destruction record at seq {seq}: {reason}")]
    Malformed { seq: u64, reason: &'static str },

    /// The chain skips or repeats a position. Records are contiguous from 1
    /// by construction, so a gap is a removed record.
    #[error("destruction log is not contiguous: expected seq {expected}, found {found}")]
    SeqMismatch { expected: u64, found: u64 },

    /// A record does not name the hash of the record before it, which is what
    /// a rewritten record looks like.
    #[error("destruction record {seq} does not link to the record before it")]
    PrevMismatch { seq: u64 },

    /// A record is not signed by the engine whose verifier was supplied, which
    /// is what a forged or re-signed record looks like.
    #[error("destruction record {seq} is not signed by this engine")]
    BadSignature { seq: u64 },
}

/// One destruction: the key that was destroyed, when, and where it sits in the
/// chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DestructionRecord {
    /// Position in the chain, from 1. The only ordering the log has.
    pub seq: u64,
    /// Hash of the record at `seq - 1`, or [`GENESIS`] for the first.
    pub prev: ChainHash,
    /// The destroyed key. An identifier, never content.
    pub key_id: KeyId,
    /// When the engine recorded the destruction. A stamp a receipt quotes, not
    /// an ordering.
    pub recorded_at_unix_ms: u64,
}

impl DestructionRecord {
    /// The canonical encoding: `seq`, `prev`, `key_id`, `recorded_at`, all
    /// big-endian and fixed-width. One record has exactly one encoding, so two
    /// engines hash and sign the same bytes.
    #[must_use]
    pub fn to_bytes(self) -> [u8; RECORD_LEN] {
        let mut out = [0u8; RECORD_LEN];
        out[0..8].copy_from_slice(&self.seq.to_be_bytes());
        out[8..40].copy_from_slice(&self.prev);
        out[40..72].copy_from_slice(self.key_id.as_bytes());
        out[72..80].copy_from_slice(&self.recorded_at_unix_ms.to_be_bytes());
        out
    }

    /// Read a record back from its canonical encoding.
    #[must_use]
    pub fn from_bytes(bytes: &[u8; RECORD_LEN]) -> Self {
        let mut seq = [0u8; 8];
        seq.copy_from_slice(&bytes[0..8]);
        let mut prev = [0u8; 32];
        prev.copy_from_slice(&bytes[8..40]);
        let mut key_id = [0u8; 32];
        key_id.copy_from_slice(&bytes[40..72]);
        let mut at = [0u8; 8];
        at.copy_from_slice(&bytes[72..80]);
        Self {
            seq: u64::from_be_bytes(seq),
            prev,
            key_id: KeyId::from_bytes(key_id),
            recorded_at_unix_ms: u64::from_be_bytes(at),
        }
    }

    /// This record's link hash, which the next record carries as its `prev`.
    ///
    /// Covers the record and not its signature: changing any field breaks both
    /// the link and the signature, while re-signing an unchanged record needs
    /// the engine's key and changes nothing a reader depends on.
    #[must_use]
    pub fn hash(&self) -> ChainHash {
        let mut preimage = Vec::with_capacity(DOMAIN.len() + RECORD_LEN);
        preimage.extend_from_slice(DOMAIN);
        preimage.extend_from_slice(&self.to_bytes());
        let d = digest(&SHA256, &preimage);
        let mut out = [0u8; 32];
        out.copy_from_slice(d.as_ref());
        out
    }

    fn preimage(&self) -> Vec<u8> {
        let mut preimage = Vec::with_capacity(DOMAIN.len() + RECORD_LEN);
        preimage.extend_from_slice(DOMAIN);
        preimage.extend_from_slice(&self.to_bytes());
        preimage
    }
}

/// A record as it is replicated and stored: fixed-width, self-contained, and
/// signed by the engine so a tenant verifies it without trusting the operator
/// who holds the replica.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SignedRecord {
    /// The destruction.
    pub record: DestructionRecord,
    /// Ed25519 over the record's domain-separated preimage.
    pub signature: [u8; SIGNATURE_LEN],
}

impl SignedRecord {
    /// The replicated form: [`SIGNED_RECORD_LEN`] bytes, record then
    /// signature.
    #[must_use]
    pub fn to_bytes(self) -> [u8; SIGNED_RECORD_LEN] {
        let mut out = [0u8; SIGNED_RECORD_LEN];
        out[0..RECORD_LEN].copy_from_slice(&self.record.to_bytes());
        out[RECORD_LEN..].copy_from_slice(&self.signature);
        out
    }

    /// Read a replicated record back.
    ///
    /// # Errors
    /// [`LogError::Malformed`] when `bytes` is not [`SIGNED_RECORD_LEN`] long,
    /// or when it names seq 0, which no record occupies.
    pub fn from_bytes(bytes: &[u8], at_seq: u64) -> Result<Self, LogError> {
        if bytes.len() != SIGNED_RECORD_LEN {
            return Err(LogError::Malformed {
                seq: at_seq,
                reason: "a replicated record is exactly 144 bytes",
            });
        }
        let mut rec = [0u8; RECORD_LEN];
        rec.copy_from_slice(&bytes[0..RECORD_LEN]);
        let mut sig = [0u8; SIGNATURE_LEN];
        sig.copy_from_slice(&bytes[RECORD_LEN..]);
        let record = DestructionRecord::from_bytes(&rec);
        if record.seq == 0 {
            return Err(LogError::Malformed {
                seq: at_seq,
                reason: "the chain is numbered from 1",
            });
        }
        Ok(Self {
            record,
            signature: sig,
        })
    }

    /// This record's link hash.
    #[must_use]
    pub fn hash(&self) -> ChainHash {
        self.record.hash()
    }
}

/// The engine's destruction-log signing key.
///
/// Held by the engine, not the operator: the signature is what separates a
/// destruction record from the operator's own note about their own conduct.
/// Where the seed lives is a deployment's choice, exactly as the KEK's is
/// ([`crate::kek_file`]).
pub struct LogSigner {
    pair: Ed25519KeyPair,
    public: [u8; SIGNING_SEED_LEN],
}

impl std::fmt::Debug for LogSigner {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LogSigner")
            .field("verifier", &hex(&self.public))
            .finish()
    }
}

impl LogSigner {
    /// Generate a signing key from the system random source.
    ///
    /// # Errors
    /// [`LogError::InvalidSigningKey`] when the random source or the key
    /// construction fails.
    pub fn generate() -> Result<Self, LogError> {
        let pair = Ed25519KeyPair::generate().map_err(|_| LogError::InvalidSigningKey)?;
        Self::from_pair(pair)
    }

    /// Build the signing key from a stored 32-byte seed, so a restart signs
    /// records a tenant can still verify against the same verifier.
    ///
    /// # Errors
    /// [`LogError::InvalidSigningKey`] when `seed` is not
    /// [`SIGNING_SEED_LEN`] bytes.
    pub fn from_seed(seed: &[u8]) -> Result<Self, LogError> {
        if seed.len() != SIGNING_SEED_LEN {
            return Err(LogError::InvalidSigningKey);
        }
        let pair =
            Ed25519KeyPair::from_seed_unchecked(seed).map_err(|_| LogError::InvalidSigningKey)?;
        Self::from_pair(pair)
    }

    fn from_pair(pair: Ed25519KeyPair) -> Result<Self, LogError> {
        let public: [u8; SIGNING_SEED_LEN] = pair
            .public_key()
            .as_ref()
            .try_into()
            .map_err(|_| LogError::InvalidSigningKey)?;
        Ok(Self { pair, public })
    }

    /// The public half, which is all a reader of the log needs.
    #[must_use]
    pub const fn verifier(&self) -> LogVerifier {
        LogVerifier(self.public)
    }

    /// Sign `record`.
    #[must_use]
    pub fn sign(&self, record: &DestructionRecord) -> SignedRecord {
        let sig = self.pair.sign(&record.preimage());
        let mut signature = [0u8; SIGNATURE_LEN];
        signature.copy_from_slice(sig.as_ref());
        SignedRecord {
            record: *record,
            signature,
        }
    }

    /// Sign arbitrary domain-separated bytes in this engine's name.
    ///
    /// §9a's erasure receipt is signed by the same key as the destruction log,
    /// so one verifier covers both the proof and the report a tenant reads.
    /// The caller owns domain separation: these bytes are signed as given.
    #[must_use]
    pub fn sign_bytes(&self, preimage: &[u8]) -> [u8; SIGNATURE_LEN] {
        let sig = self.pair.sign(preimage);
        let mut out = [0u8; SIGNATURE_LEN];
        out.copy_from_slice(sig.as_ref());
        out
    }
}

/// The public half of the engine's signing key: enough to verify the log, not
/// enough to extend it. An operator replaying missing records into a keystore
/// needs only this.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LogVerifier([u8; SIGNING_SEED_LEN]);

impl LogVerifier {
    /// Take a verifier from stored public-key bytes.
    ///
    /// # Errors
    /// [`LogError::InvalidSigningKey`] when `bytes` is not
    /// [`SIGNING_SEED_LEN`] long.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, LogError> {
        let key: [u8; SIGNING_SEED_LEN] =
            bytes.try_into().map_err(|_| LogError::InvalidSigningKey)?;
        Ok(Self(key))
    }

    /// The public-key bytes, as a receipt or a tenant-facing document carries
    /// them.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; SIGNING_SEED_LEN] {
        &self.0
    }

    /// Check one record's signature.
    ///
    /// # Errors
    /// [`LogError::BadSignature`] when the record was not signed by this key.
    /// Check a signature over arbitrary domain-separated bytes.
    ///
    /// The counterpart to [`LogSigner::sign_bytes`], for §9a's receipt chain.
    ///
    /// # Errors
    /// [`LogError::BadSignature`] when these bytes were not signed by this key.
    /// Its `seq` is zero: a receipt has no destruction-log sequence number, and
    /// a receipt that will not verify is not a log record that will not verify.
    pub fn verify_bytes(
        &self,
        preimage: &[u8],
        signature: &[u8; SIGNATURE_LEN],
    ) -> Result<(), LogError> {
        UnparsedPublicKey::new(&ED25519, &self.0)
            .verify(preimage, signature)
            .map_err(|_| LogError::BadSignature { seq: 0 })
    }

    pub fn verify(&self, signed: &SignedRecord) -> Result<(), LogError> {
        UnparsedPublicKey::new(&ED25519, &self.0)
            .verify(&signed.record.preimage(), &signed.signature)
            .map_err(|_| LogError::BadSignature {
                seq: signed.record.seq,
            })
    }
}

/// Verify a run of records and return the hash at its end.
///
/// `first_seq` and `prev` say where the run is expected to start and what it
/// must link onto — `(1, GENESIS)` verifies the whole chain, which is what
/// detects a record rewritten anywhere in it. Verifying from a later
/// checkpoint inherits only that checkpoint's assurance.
///
/// # Errors
/// [`LogError::SeqMismatch`] for a gap or a repeat, [`LogError::PrevMismatch`]
/// for a broken link, [`LogError::BadSignature`] for a record this engine did
/// not sign.
pub fn verify_chain(
    records: &[SignedRecord],
    first_seq: u64,
    prev: ChainHash,
    verifier: &LogVerifier,
) -> Result<ChainHash, LogError> {
    let mut expected_prev = prev;
    for (expected_seq, signed) in (first_seq..).zip(records.iter()) {
        if signed.record.seq != expected_seq {
            return Err(LogError::SeqMismatch {
                expected: expected_seq,
                found: signed.record.seq,
            });
        }
        if signed.record.prev != expected_prev {
            return Err(LogError::PrevMismatch {
                seq: signed.record.seq,
            });
        }
        verifier.verify(signed)?;
        expected_prev = signed.hash();
    }
    Ok(expected_prev)
}

/// Lower-case hex of `bytes`: how key ids, bindings and verifiers are rendered
/// wherever this crate prints one.
#[must_use]
pub fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(seq: u64, prev: ChainHash, tag: u8) -> DestructionRecord {
        DestructionRecord {
            seq,
            prev,
            key_id: KeyId::from_bytes([tag; 32]),
            recorded_at_unix_ms: 1_700_000_000_000 + seq,
        }
    }

    fn chain(signer: &LogSigner, len: u64) -> Vec<SignedRecord> {
        let mut out: Vec<SignedRecord> = Vec::new();
        let mut prev = GENESIS;
        for seq in 1..=len {
            let signed = signer.sign(&record(seq, prev, u8::try_from(seq).unwrap()));
            prev = signed.hash();
            out.push(signed);
        }
        out
    }

    #[test]
    fn a_record_survives_its_canonical_encoding_unchanged() {
        let r = record(7, [3u8; 32], 9);
        let bytes = r.to_bytes();
        assert_eq!(bytes.len(), RECORD_LEN);
        assert_eq!(DestructionRecord::from_bytes(&bytes), r);
    }

    #[test]
    fn a_replicated_record_is_fixed_width_and_round_trips() {
        let signer = LogSigner::generate().unwrap();
        let signed = signer.sign(&record(1, GENESIS, 1));
        let bytes = signed.to_bytes();
        assert_eq!(bytes.len(), SIGNED_RECORD_LEN);
        assert_eq!(SignedRecord::from_bytes(&bytes, 1).unwrap(), signed);
    }

    #[test]
    fn a_short_frame_is_refused_rather_than_padded() {
        assert!(matches!(
            SignedRecord::from_bytes(&[0u8; 100], 4),
            Err(LogError::Malformed { seq: 4, .. })
        ));
    }

    #[test]
    fn a_frame_claiming_seq_zero_is_refused() {
        assert!(matches!(
            SignedRecord::from_bytes(&[0u8; SIGNED_RECORD_LEN], 1),
            Err(LogError::Malformed { seq: 1, .. })
        ));
    }

    #[test]
    fn a_well_formed_chain_verifies_from_genesis() {
        let signer = LogSigner::generate().unwrap();
        let records = chain(&signer, 4);
        let head = verify_chain(&records, 1, GENESIS, &signer.verifier()).unwrap();
        assert_eq!(head, records[3].hash());
    }

    #[test]
    fn the_chain_detects_a_rewritten_record() {
        // Rewriting a record in place keeps every seq and every signature the
        // operator already holds for the records after it, so the link hash is
        // the only thing that catches it.
        let signer = LogSigner::generate().unwrap();
        let mut records = chain(&signer, 3);
        records[1] = signer.sign(&record(2, records[0].hash(), 0xee));
        assert_eq!(
            verify_chain(&records, 1, GENESIS, &signer.verifier()),
            Err(LogError::PrevMismatch { seq: 3 }),
            "the record after the rewrite no longer links"
        );
    }

    #[test]
    fn the_chain_detects_a_removed_record() {
        let signer = LogSigner::generate().unwrap();
        let mut records = chain(&signer, 3);
        records.remove(1);
        assert_eq!(
            verify_chain(&records, 1, GENESIS, &signer.verifier()),
            Err(LogError::SeqMismatch {
                expected: 2,
                found: 3
            })
        );
    }

    #[test]
    fn a_chain_that_does_not_start_at_genesis_is_missing_records() {
        let signer = LogSigner::generate().unwrap();
        let records = chain(&signer, 2);
        assert_eq!(
            verify_chain(&records[1..], 1, GENESIS, &signer.verifier()),
            Err(LogError::SeqMismatch {
                expected: 1,
                found: 2
            })
        );
    }

    #[test]
    fn a_record_signed_by_another_engine_does_not_verify() {
        let ours = LogSigner::generate().unwrap();
        let theirs = LogSigner::generate().unwrap();
        let records = chain(&theirs, 1);
        assert_eq!(
            verify_chain(&records, 1, GENESIS, &ours.verifier()),
            Err(LogError::BadSignature { seq: 1 })
        );
    }

    #[test]
    fn a_tampered_field_breaks_the_signature_as_well_as_the_link() {
        let signer = LogSigner::generate().unwrap();
        let mut signed = signer.sign(&record(1, GENESIS, 1));
        signed.record.key_id = KeyId::from_bytes([0xab; 32]);
        assert_eq!(
            signer.verifier().verify(&signed),
            Err(LogError::BadSignature { seq: 1 })
        );
    }

    #[test]
    fn a_signature_is_bound_to_the_destruction_log_and_nothing_else() {
        // The preimage is domain-separated, so a signature produced over the
        // bare 80 bytes elsewhere in Brain does not verify as a record.
        let signer = LogSigner::generate().unwrap();
        let r = record(1, GENESIS, 1);
        let bare = signer.pair.sign(&r.to_bytes());
        let mut signature = [0u8; SIGNATURE_LEN];
        signature.copy_from_slice(bare.as_ref());
        assert_eq!(
            signer.verifier().verify(&SignedRecord {
                record: r,
                signature
            }),
            Err(LogError::BadSignature { seq: 1 })
        );
    }

    #[test]
    fn a_stored_seed_reproduces_the_same_verifier_after_a_restart() {
        let seed = [42u8; SIGNING_SEED_LEN];
        let before = LogSigner::from_seed(&seed).unwrap();
        let after = LogSigner::from_seed(&seed).unwrap();
        assert_eq!(before.verifier(), after.verifier());

        let signed = before.sign(&record(1, GENESIS, 1));
        after.verifier().verify(&signed).unwrap();
    }

    #[test]
    fn a_seed_of_the_wrong_length_is_rejected() {
        assert_eq!(
            LogSigner::from_seed(&[0u8; 16]).err(),
            Some(LogError::InvalidSigningKey)
        );
        assert_eq!(
            LogVerifier::from_bytes(&[0u8; 8]).err(),
            Some(LogError::InvalidSigningKey)
        );
    }

    #[test]
    fn the_signer_debug_carries_no_private_key_material() {
        let signer = LogSigner::from_seed(&[42u8; SIGNING_SEED_LEN]).unwrap();
        let rendered = format!("{signer:?}");
        assert!(
            !rendered.contains(&hex(&[42u8; SIGNING_SEED_LEN])),
            "{rendered}"
        );
        assert!(
            rendered.contains(&hex(signer.verifier().as_bytes())),
            "{rendered}"
        );
    }

    #[test]
    fn the_record_carries_an_identifier_and_a_time_and_no_room_for_content() {
        // A destruction log is a durable record about a person that no key
        // reaches, so its width is the guarantee that it holds nothing
        // erasable.
        assert_eq!(RECORD_LEN, 8 + 32 + 32 + 8);
    }
}
