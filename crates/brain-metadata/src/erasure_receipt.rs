//! §9a's **erasure receipt**: the report on an erasure. The destruction log
//! is the proof; a receipt is what a tenant is handed, and it is worth
//! something only because it carries the limit as well as the guarantee.
//!
//! **The receipt contains nothing erasable.** Identifiers, counts and
//! timestamps only — the namespace and subject, the spaces covered, the rows
//! affected, the destroyed keys' identifiers, and the positions those
//! destructions occupy in the destruction log. Never content. Because it holds
//! no subject content it never itself needs erasing, and that is the whole of
//! the immutable-yet-erasable resolution.
//!
//! **It carries the not-reached register, because a receipt naming only the
//! guarantee would be a narrower truth presented as a complete one.**
//! Destroying a key reaches one column of the payload register and leaves
//! another, so the enumeration of what was left travels with the receipt as
//! [`ErasureReceipt::render`]'s text, and that enumeration's count and digest
//! sit inside the signed bytes.
//!
//! **What the register digest proves, and what a tenant must not read into
//! it.** The digest is taken over this build's own enumeration — [`NOT_REACHED`]
//! — so it is tamper-evidence over the disclosure and not evidence of its
//! completeness. Two things follow, and a tenant is owed both:
//!
//! - A class this build never enumerated is absent from the digest, from the
//!   rendered text and from every receipt ever issued, and no signature
//!   anywhere disagrees. The signature binds what was disclosed; it never
//!   attests that the disclosure was whole.
//! - Two receipts carrying different counts or digests prove that the
//!   enumeration moved between them and never which way. A class added and a
//!   class withdrawn leave identical evidence, so a tenant holding two digests
//!   learns that the disclosure changed and nothing about whether it became
//!   truer.
//!
//! The honest reading is therefore the narrow one: a receipt is a complete
//! disclosure of what one build enumerated, and a comparison across receipts
//! is a change detector and not an audit.
//!
//! **`bytes_affected` is deliberately absent.** No step of phase 1 measures
//! bytes, and a number nobody computed inside a signed record is worse than
//! its absence.
//!
//! **An amendment is an appended record, never a rewrite.** A receipt names
//! phase 2's deadline and is completed by phase 2; a hash chain cannot carry a
//! mutated record, so the completion is a second receipt in the chain naming
//! the one it completes.
//!
//! **The chain is tamper-evident against an outsider, and its head is what
//! makes it evidence against the operator.** The log exposes its head so an
//! operator can anchor it to write-once storage under separate custody on the
//! anchor cadence. Nothing in this engine publishes that anchor today, so
//! until it does, a chain the operator can rewrite along with its hashes is
//! evidence against an outsider only. Stated, not assumed.
//!
//! **What the receipt cannot say.** An erasure reaches what the engine stored
//! and nothing an agent already did with it; the receipt's scope is the engine.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use brain_crypto::{SIGNATURE_LEN, SIGNING_SEED_LEN};
use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};

const DOMAIN_REGISTER: &[u8] = b"brain/erasure-receipt/not-reached/v1\0";
const DOMAIN_RECEIPT: &[u8] = b"brain/erasure-receipt/v1\0";

/// One class a key destruction does not reach, and what covers it instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NotReachedClass {
    /// The class, in the payload register's own terms.
    pub class: &'static str,
    /// What covers it instead. An entry whose cover is `"nothing"` is a
    /// disclosed hole, not a reassurance.
    pub covered_by: &'static str,
}

/// The payload register's not-reached column, in full.
///
/// A receipt that named the guarantee without this column would be a false
/// assurance. Every entry carries its cover, because an entry without one is
/// an unfinished entry and not a disclosure.
///
/// **This array is the register every receipt is issued under.** The
/// architecture document's payload register is a second enumeration of the
/// same classes, maintained by review alongside this one. Nothing in this
/// engine reads it: [`not_reached_digest`] hashes this array, and
/// [`ReceiptLog::append`] stamps this array's length and that digest into the
/// signed preimage. Editing the document therefore changes no receipt, and a
/// class the document names but this array omits is absent from every receipt
/// ever issued.
///
/// Declaration order follows the document's column, so reconciling the two is
/// a diff rather than a search. They are not identical: the document still
/// carries a relation link record's properties blob as a plaintext class, and
/// this build seals that blob at the producer and refuses a properties blob
/// that names no contributing subject, so a subject erasure reaches it and it
/// is not a hole to disclose. A class the document names is enumerated here
/// only when this build's own code leaves it unreached. The LLM cache is not
/// one: a cached response is sealed under its subject's data key and addressed
/// by a digest under the same key, so a key destruction reaches both.
///
/// Holding the two in agreement is review work that no build step can check,
/// and by the register's own rule a new place a payload or an identifier is
/// written is an entry in this column before it is code.
pub const NOT_REACHED: [NotReachedClass; 33] = [
    NotReachedClass { class: "a memory's text, write-artifact bundle and embedding where the memory names no subject", covered_by: "the space-level payload key: a space purge destroys it, and no subject erasure can name it. Cover, not erasure" },
    NotReachedClass { class: "the aid vector tables", covered_by: "droppability. The rows live outside the row store and outside the snapshot set, and the file is dropped by phase 1, by a space purge, by FORGET, by slot reclaim and by statement retirement" },
    NotReachedClass {
        class: "lexical term postings, and graph adjacency",
        covered_by: "postings are keyed term digests stored in the records database, so they sit \
            inside the snapshot set and a pre-erasure snapshot retains them: snapshot retention, \
            and nothing else. FORGET removes them from the live store. Graph adjacency is rebuilt \
            away by phase 2 and is excluded from the snapshot set",
    },
    NotReachedClass {
        class: "the trigram index and entity vectors",
        covered_by: "in the live store, the trigram index is torn down with the last readable \
            mention. The entity vector row is unlinked from the B-tree at the same point, not \
            overwritten. Its plaintext bytes remain in a freed page of the live database file \
            until redb reuses that page, which nothing in this engine forces. A file-level copy \
            of the store taken after erasure can still contain the vector. In a pre-erasure \
            snapshot or a post-erasure file-level copy, snapshot retention and nothing else",
    },
    NotReachedClass {
        class: "the resident search indexes: memory HNSW, entity HNSW, statement-question index, \
            HyPE pool and per-space graph cache",
        covered_by: "nothing until the indexes are rebuilt. An erased subject's plaintext \
            vectors remain in them until then. A recall with include_text=false can still \
            return the memory's id and a similarity score computed against its erased vector. \
            With include_text=true the refused text read fails the whole recall. The index \
            snapshot carries the same plaintext vectors at rest; restarting does not clear them",
    },
    NotReachedClass {
        class: "the pooled lexical writer's heap",
        covered_by: "not zeroed by erasure. Bounded by the holding process's lifetime: a process \
            holding it can retain the plaintext until it exits",
    },
    NotReachedClass { class: "the derivation workers' buffers", covered_by: "not zeroable: cancellation is not promised. Bounded by the fence dropping their output, and by the provider's retention class" },
    NotReachedClass {
        class: "the resident decrypted view",
        covered_by: "not zeroed by erasure. Bounded by the holding process's lifetime: a process \
            holding it can retain the plaintext until it exits. Swap and core dumps are an \
            operator-environment concern",
    },
    NotReachedClass { class: "a provider's own copy of text sent out", covered_by: "the endpoint's retention and training class, named in this receipt" },
    NotReachedClass { class: "the content-dedup index", covered_by: "the digests are keyed under a per-space-and-subject MAC key that phase 1 destroys, so even a pre-erasure copy of the index admits no probe" },
    NotReachedClass { class: "the WAL record's plaintext pinned context", covered_by: "nothing. An Inactive space that is never activated never advances past it, and the WAL is shard-wide" },
    NotReachedClass { class: "the plaintext scope columns in a pre-erasure snapshot, and the namespace registry's subject-to-space index in a backup of it", covered_by: "snapshot retention, and nothing else. This is the membership residue the erasure does not close" },
    NotReachedClass { class: "the shadow vector set during a re-embedding", covered_by: "transience. It is written under the subject's own keys, so the subject's data key still reaches it, and an abandoned migration discards it" },
    NotReachedClass { class: "CONSOLIDATE's text and vector in the WAL, and MIGRATE_EMBEDDING's new vector for a row naming no subject", covered_by: "the space-level payload key. Both kinds are sealed at the producer and a record that cannot be sealed is never appended, so neither carries plaintext into the log; but a summary names no contributing subject, so no subject erasure can name the key it is under. A purge, not erasure. MIGRATE_EMBEDDING's vector for a row that does name a subject is sealed under that subject's data key, which phase 1 destroys" },
    NotReachedClass { class: "every phase-body record in the WAL: entity spellings, canonical names, statement bodies", covered_by: "nothing but WAL retention, which is a watermark and not a key. A replay re-seals what it writes into the row store, and the record it read from stays plaintext in the log" },
    NotReachedClass { class: "a legal hold record naming a namespace, a space and a subject", covered_by: "the legal hold retention bound, which is a policy and not a key. The record holds no content, and by construction it outlives every erasure it refuses, because the erasure was refused precisely because the hold stands" },
    NotReachedClass { class: "a consolidated memory's text and vector", covered_by: "the space-level payload key, because consolidation writes its representative as a row naming no subject, so no subject erasure can name it and the remedy is a space purge. Also by inoperability wherever no summarizer is configured, which is not cover by design" },
    NotReachedClass { class: "a suppression list, which must retain the content it matches on", covered_by: "being opt-in and off by default. The paradox is stated rather than solved" },
    NotReachedClass { class: "a retained prior operator partition, whose pseudonym salt dies with the space and not the subject", covered_by: "operator-partition retention, which needs its own bound and has none. A gap rather than a mechanism" },
    NotReachedClass { class: "the eval cue set and pinned corpus", covered_by: "first-party custody, a named retention, and no subject identifier in a cue" },
    NotReachedClass { class: "a derivation dead-letter record", covered_by: "the dead-letter deadline, after which it is dropped, and carrying the ciphertext payload rather than a copy of the plaintext" },
    NotReachedClass { class: "an export artifact once handed over", covered_by: "the tenant's own retention. Its lifetime is theirs" },
    NotReachedClass { class: "the namespace knowledge base", covered_by: "the validator that admits identifiers by shape rather than identifying content. Phase 1 never reaches it: it sits under a namespace-level ordinal with no subject key" },
    NotReachedClass { class: "the read log, this receipt chain, and the keystore's tombstone chain", covered_by: "holding no content by design, and the audit retention bound. Identifier records naming the namespace and subject, durable for years and deliberately outside every key" },
    NotReachedClass { class: "per-row writer identity", covered_by: "phase 1's overwrite of the row's plaintext identifier columns, scope and writer alike" },
    NotReachedClass { class: "a writer id on every evidence citation", covered_by: "nothing. The extractor stamps a constant writer channel on an extracted claim rather than the source write's, so those citations relate to no subject, and blanking every entry citing an erased memory would destroy the audit chain for parties who were not erased" },
    NotReachedClass { class: "the idempotency store", covered_by: "its own window" },
    NotReachedClass { class: "the Offloaded archive's non-payload columns", covered_by: "nothing bounds a retained prior published copy. Phase 1's overwrite reaches the live store only, so scope and timestamps survive in object storage until that dataset's next publish" },
    NotReachedClass { class: "knowledge-base reference columns on rows", covered_by: "the same validator as the knowledge base itself, with the same stated limit: it may name a person" },
    NotReachedClass { class: "a session's caller-supplied correlation id", covered_by: "phase 1's identifier overwrite, which must name it explicitly" },
    NotReachedClass { class: "the re-embedding plaintext input", covered_by: "a retention share, and nothing else. A re-embedding job is space-scoped and has no single subject epoch for the fence to compare" },
    NotReachedClass { class: "entity name tags", covered_by: "dying with the entity row that holds them, and in a pre-erasure snapshot, snapshot retention. A holder of the space key can confirm from such a snapshot that an entity of a given name existed, which is a name oracle and not a content copy" },
    NotReachedClass { class: "a keystore backup older than a destruction", covered_by: "the keystore's open rule. A keystore opens only at the anchored destruction log's head, so a backup behind that head does not open until the missing destructions are replayed into it, and destruction log retention outlives any keystore backup" },
];

const _: () = assert!(NOT_REACHED.len() == 33);

/// The register's canonical rendering: one line per class, `class` then
/// `covered_by`, tab-separated, newline-terminated, in declaration order.
///
/// What a receipt is handed with, and the preimage its digest is taken over,
/// so the text a tenant reads and the bytes the signature covers are the same
/// enumeration.
#[must_use]
pub fn render_not_reached() -> String {
    let mut out = String::new();
    for entry in NOT_REACHED {
        writeln!(&mut out, "{}\t{}", entry.class, entry.covered_by).expect("String cannot fail");
    }
    out
}

/// A digest over [`render_not_reached`], bound into every receipt.
#[must_use]
pub fn not_reached_digest() -> [u8; 32] {
    let rendered = render_not_reached();
    let mut bytes = Vec::with_capacity(DOMAIN_REGISTER.len() + rendered.len());
    bytes.extend_from_slice(DOMAIN_REGISTER);
    bytes.extend_from_slice(rendered.as_bytes());
    *blake3::hash(&bytes).as_bytes()
}

/// Signs a receipt in the engine's name.
pub trait ReceiptSigner {
    /// The public half a tenant verifies against.
    fn verifier(&self) -> [u8; SIGNING_SEED_LEN];
    /// Sign a domain-separated preimage.
    fn sign_receipt(&self, preimage: &[u8]) -> [u8; SIGNATURE_LEN];
}

// The destruction-log signer must expose sign_bytes, so the receipt chain is signed by the same key as the proof it cites.
impl ReceiptSigner for brain_crypto::LogSigner {
    fn verifier(&self) -> [u8; SIGNING_SEED_LEN] {
        *brain_crypto::LogSigner::verifier(self).as_bytes()
    }
    fn sign_receipt(&self, preimage: &[u8]) -> [u8; SIGNATURE_LEN] {
        self.sign_bytes(preimage)
    }
}

/// What a receipt is about.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiptKind {
    /// The immediate destruction. This is the guarantee.
    Phase1,
    /// The structural rebuild completing, naming the receipt it completes.
    Phase2Completion { completes_seq: u64 },
}

/// One configured endpoint stored text was sent to.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct EndpointRetention {
    pub endpoint: String,
    pub retention: String,
    pub trains_on_prompts: bool,
}

/// What phase 1 touched. Bytes are absent because no step of phase 1 measures
/// bytes; an uncomputed number inside a signed record would be worse than its
/// absence.
#[derive(
    rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, Copy, Default, PartialEq, Eq,
)]
pub struct ErasureCounts {
    pub keys_destroyed: u64,
    pub mentions_removed: u64,
    pub entity_rows_orphaned: u64,
    pub relation_rows_removed: u64,
    pub relation_rows_unattributed: u64,
    pub memory_rows_unnamed: u64,
    pub statement_rows_unnamed: u64,
    pub properties_dropped: u64,
    pub citations_dropped: u64,
    pub dedup_entries_dropped: u64,
    pub aids_dropped: u64,
}

/// A receipt as it is stored and signed.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq, Eq)]
pub struct ErasureReceipt {
    pub seq: u64,
    /// The previous receipt's link hash, or all zeros for the first.
    pub prev: [u8; 32],
    pub kind: ReceiptKind,
    pub namespace: String,
    pub subject_bytes: [u8; 16],
    pub spaces: Vec<[u8; 16]>,
    pub destroyed_key_ids: Vec<[u8; 32]>,
    /// Where each destruction sits in the destruction log, so a tenant can go from the report to the proof without the operator's help.
    pub destruction_seqs: Vec<u64>,
    pub counts: ErasureCounts,
    pub issued_at_unix_ms: u64,
    /// The deadline phase 2 is measured against. Its anchor is the instant a pass first observed the scope to hold orphaned rows, recorded beside those rows. No such record exists yet, so this receipt carries the deadline and `issued_at_unix_ms` as the anchor's upper bound. A window measured from here is never longer than the real one, so a miss can be reported early and never late.
    pub phase2_deadline_unix_ms: u64,
    pub not_reached_count: u32,
    pub not_reached_digest: [u8; 32],
    pub endpoints: Vec<EndpointRetention>,
    /// Whether the caller stated the endpoint set at all. An empty list with `false` means nobody told the receipt, not that no endpoint held a copy.
    pub endpoints_stated: bool,
    /// The public half the signature checks against, carried so the receipt is self-describing.
    pub verifier: [u8; 32],
}
crate::impl_redb_rkyv_value!(ErasureReceipt, "brain_metadata::ErasureReceipt");

impl ErasureReceipt {
    /// The disclosure every receipt carries: structural drift is observable to a party with before-and-after query access, and to anyone who can diff two published operator snapshots. A full index rebuild does not remove it, so phase 2 is not an answer to it. A guarantee that quietly excludes a known failure is worse than a narrower one stated plainly.
    #[must_use]
    pub const fn structural_drift_disclosure() -> &'static str {
        "structural drift is observable to a party with before-and-after query access, and to anyone who can diff two published operator snapshots. A full index rebuild does not remove it, so phase 2 is not an answer to it. A guarantee that quietly excludes a known failure is worse than a narrower one stated plainly."
    }

    fn preimage(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(DOMAIN_RECEIPT);
        out.extend_from_slice(&self.seq.to_be_bytes());
        out.extend_from_slice(&self.prev);
        match self.kind {
            ReceiptKind::Phase1 => {
                out.push(0);
                out.extend_from_slice(&0u64.to_be_bytes());
            }
            ReceiptKind::Phase2Completion { completes_seq } => {
                out.push(1);
                out.extend_from_slice(&completes_seq.to_be_bytes());
            }
        }
        push_string(&mut out, &self.namespace);
        out.extend_from_slice(&self.subject_bytes);
        push_u32(&mut out, self.spaces.len());
        for item in &self.spaces {
            out.extend_from_slice(item);
        }
        push_u32(&mut out, self.destroyed_key_ids.len());
        for item in &self.destroyed_key_ids {
            out.extend_from_slice(item);
        }
        push_u32(&mut out, self.destruction_seqs.len());
        for item in &self.destruction_seqs {
            out.extend_from_slice(&item.to_be_bytes());
        }
        for item in [
            self.counts.keys_destroyed,
            self.counts.mentions_removed,
            self.counts.entity_rows_orphaned,
            self.counts.relation_rows_removed,
            self.counts.relation_rows_unattributed,
            self.counts.memory_rows_unnamed,
            self.counts.statement_rows_unnamed,
            self.counts.properties_dropped,
            self.counts.citations_dropped,
            self.counts.dedup_entries_dropped,
            self.counts.aids_dropped,
        ] {
            out.extend_from_slice(&item.to_be_bytes());
        }
        out.extend_from_slice(&self.issued_at_unix_ms.to_be_bytes());
        out.extend_from_slice(&self.phase2_deadline_unix_ms.to_be_bytes());
        out.extend_from_slice(&self.not_reached_count.to_be_bytes());
        out.extend_from_slice(&self.not_reached_digest);
        push_u32(&mut out, self.endpoints.len());
        for endpoint in &self.endpoints {
            push_string(&mut out, &endpoint.endpoint);
            push_string(&mut out, &endpoint.retention);
            out.push(endpoint.trains_on_prompts as u8);
        }
        out.push(self.endpoints_stated as u8);
        out.extend_from_slice(&self.verifier);
        out
    }

    /// The domain-separated bytes signed by the engine. Every variable-length field is length-prefixed, so no two different receipts share an encoding.
    fn signing_preimage(&self) -> Vec<u8> {
        self.preimage()
    }

    /// This receipt's link hash, which the next receipt carries as `prev`.
    #[must_use]
    pub fn hash(&self) -> [u8; 32] {
        *blake3::hash(&self.preimage()).as_bytes()
    }

    /// The tenant-facing document, including the complete not-reached register.
    #[must_use]
    pub fn render(&self) -> String {
        let mut out = String::new();
        writeln!(&mut out, "seq: {}", self.seq).expect("String cannot fail");
        writeln!(&mut out, "namespace: {}", self.namespace).expect("String cannot fail");
        writeln!(&mut out, "subject: {:02x?}", self.subject_bytes).expect("String cannot fail");
        writeln!(&mut out, "spaces: {:02x?}", self.spaces).expect("String cannot fail");
        writeln!(
            &mut out,
            "destroyed key ids: {:02x?}",
            self.destroyed_key_ids
        )
        .expect("String cannot fail");
        writeln!(&mut out, "destruction seqs: {:?}", self.destruction_seqs)
            .expect("String cannot fail");
        writeln!(&mut out, "counts: {:?}", self.counts).expect("String cannot fail");
        writeln!(&mut out, "issued at unix ms: {}", self.issued_at_unix_ms)
            .expect("String cannot fail");
        writeln!(
            &mut out,
            "phase 2 deadline unix ms: {}",
            self.phase2_deadline_unix_ms
        )
        .expect("String cannot fail");
        writeln!(&mut out, "not reached count: {}", self.not_reached_count)
            .expect("String cannot fail");
        writeln!(
            &mut out,
            "not reached digest: {:02x?}",
            self.not_reached_digest
        )
        .expect("String cannot fail");
        writeln!(
            &mut out,
            "structural drift: {}",
            Self::structural_drift_disclosure()
        )
        .expect("String cannot fail");
        if self.endpoints_stated {
            writeln!(&mut out, "endpoints:").expect("String cannot fail");
            for endpoint in &self.endpoints {
                writeln!(
                    &mut out,
                    "  {}: retention={}, trains_on_prompts={}",
                    endpoint.endpoint, endpoint.retention, endpoint.trains_on_prompts
                )
                .expect("String cannot fail");
            }
        } else {
            writeln!(&mut out, "provider endpoints: not stated").expect("String cannot fail");
        }
        writeln!(
            &mut out,
            "not reached ({} classes):",
            self.not_reached_count
        )
        .expect("String cannot fail");
        out.push_str(&render_not_reached());
        out
    }
}

fn push_u32(out: &mut Vec<u8>, value: usize) {
    out.extend_from_slice(&(value as u32).to_be_bytes());
}
fn push_string(out: &mut Vec<u8>, value: &str) {
    push_u32(out, value.len());
    out.extend_from_slice(value.as_bytes());
}

/// A receipt with the engine's signature over it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedReceipt {
    pub receipt: ErasureReceipt,
    pub signature: [u8; SIGNATURE_LEN],
}

/// Everything a caller supplies; the chain supplies the rest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReceiptDraft {
    pub kind: ReceiptKind,
    pub namespace: String,
    pub subject_bytes: [u8; 16],
    pub spaces: Vec<[u8; 16]>,
    pub destroyed_key_ids: Vec<[u8; 32]>,
    pub destruction_seqs: Vec<u64>,
    pub counts: ErasureCounts,
    pub issued_at_unix_ms: u64,
    pub phase2_deadline_unix_ms: u64,
    pub endpoints: Vec<EndpointRetention>,
    pub endpoints_stated: bool,
}

/// Why the receipt chain could not be opened, read, verified or extended.
#[derive(thiserror::Error, Debug)]
pub enum ReceiptError {
    /// The chain file was written by a build this one cannot read. Refused at open, never migrated and never dropped.
    #[error("the erasure receipt chain is at format {found}, and this build writes {expected}")]
    Format { found: u32, expected: u32 },
    /// A receipt does not name the hash of the receipt before it.
    #[error("erasure receipt {seq} does not link to the receipt before it")]
    PrevMismatch { seq: u64 },
    /// The chain skips or repeats a position.
    #[error("the erasure receipt chain is not contiguous: expected {expected}, found {found}")]
    SeqMismatch { expected: u64, found: u64 },
    /// A stored receipt carries no signature, or one this engine did not make.
    #[error("erasure receipt {seq} is not signed by this engine")]
    BadSignature { seq: u64 },
    /// A receipt names a position no receipt occupies.
    #[error("no erasure receipt at {seq}")]
    NoSuchReceipt { seq: u64 },
    /// A phase 2 completion names a receipt that is not a phase 1 receipt.
    #[error("erasure receipt {seq} is not a phase 1 receipt and cannot be completed")]
    NotCompletable { seq: u64 },
    #[error("erasure receipt chain io at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("erasure receipt chain storage: {0}")]
    Storage(String),
}

/// The receipt chain's file, beside the row store.
pub const ERASURE_RECEIPTS_FILE: &str = "erasure_receipts.redb";
/// The chain file's own format.
pub const ERASURE_RECEIPT_FORMAT: u32 = 1;

const RECEIPTS_TABLE: TableDefinition<'static, u64, ErasureReceipt> =
    TableDefinition::new("erasure_receipts");
const SIGNATURES_TABLE: TableDefinition<'static, u64, [u8; SIGNATURE_LEN]> =
    TableDefinition::new("erasure_receipt_signatures");
const RECEIPT_META_TABLE: TableDefinition<'static, &'static str, u32> =
    TableDefinition::new("__receipt_meta");
const RECEIPT_FORMAT_KEY: &str = "receipt_format";

/// One namespace's erasure receipt chain.
pub struct ReceiptLog {
    db: Database,
    path: PathBuf,
}

impl std::fmt::Debug for ReceiptLog {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReceiptLog")
            .field("path", &self.path)
            .finish()
    }
}

fn storage<E: std::fmt::Display>(what: &str, error: E) -> ReceiptError {
    ReceiptError::Storage(format!("{what}: {error}"))
}

impl ReceiptLog {
    /// The page cache one namespace's chain grows to before redb evicts. A
    /// chain is opened for one append or one verification and closed after
    /// it, and an append touches the head and the pages it writes, so 256 KiB
    /// — sixty-four pages — holds every page one operation reads.
    pub const CACHE_BYTES: usize = 256 * 1024;

    /// Create or open the receipt chain with [`Self::CACHE_BYTES`] of page
    /// cache, refusing an unstamped non-empty file or a stale format.
    ///
    /// # Errors
    /// Returns [`ReceiptError::Format`] for a missing or unsupported stamp on a non-empty chain, [`ReceiptError::Io`] for filesystem faults, and [`ReceiptError::Storage`] for redb faults.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, ReceiptError> {
        Self::open_with_cache(path, Self::CACHE_BYTES)
    }

    /// Create or open the receipt chain with `cache_bytes` of page cache, on
    /// the same terms as [`Self::open`].
    ///
    /// # Errors
    /// As [`Self::open`].
    pub fn open_with_cache(
        path: impl AsRef<Path>,
        cache_bytes: usize,
    ) -> Result<Self, ReceiptError> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|source| ReceiptError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let db = Database::builder()
            .set_cache_size(cache_bytes)
            .create(&path)
            .map_err(|e| storage("opening database", e))?;
        let stamped = {
            let txn = db.begin_read().map_err(|e| storage("beginning read", e))?;
            match txn.open_table(RECEIPT_META_TABLE) {
                Ok(table) => table
                    .get(RECEIPT_FORMAT_KEY)
                    .map_err(|e| storage("reading format", e))?
                    .map(|v| v.value()),
                Err(redb::TableError::TableDoesNotExist(_)) => None,
                Err(e) => return Err(storage("opening metadata table", e)),
            }
        };
        if let Some(found) = stamped {
            if found != ERASURE_RECEIPT_FORMAT {
                return Err(ReceiptError::Format {
                    found,
                    expected: ERASURE_RECEIPT_FORMAT,
                });
            }
        } else {
            let nonempty = {
                let txn = db
                    .begin_read()
                    .map_err(|e| storage("beginning emptiness check", e))?;
                let receipts = match txn.open_table(RECEIPTS_TABLE) {
                    Ok(t) => t
                        .iter()
                        .map_err(|e| storage("reading receipts", e))?
                        .next()
                        .is_some(),
                    Err(redb::TableError::TableDoesNotExist(_)) => false,
                    Err(e) => return Err(storage("opening receipts table", e)),
                };
                let signatures = match txn.open_table(SIGNATURES_TABLE) {
                    Ok(t) => t
                        .iter()
                        .map_err(|e| storage("reading signatures", e))?
                        .next()
                        .is_some(),
                    Err(redb::TableError::TableDoesNotExist(_)) => false,
                    Err(e) => return Err(storage("opening signatures table", e)),
                };
                receipts || signatures
            };
            if nonempty {
                return Err(ReceiptError::Format {
                    found: 0,
                    expected: ERASURE_RECEIPT_FORMAT,
                });
            }
            let txn = db
                .begin_write()
                .map_err(|e| storage("beginning initialization", e))?;
            {
                let mut meta = txn
                    .open_table(RECEIPT_META_TABLE)
                    .map_err(|e| storage("opening metadata table", e))?;
                meta.insert(RECEIPT_FORMAT_KEY, &ERASURE_RECEIPT_FORMAT)
                    .map_err(|e| storage("stamping format", e))?;
            }
            txn.open_table(RECEIPTS_TABLE)
                .map_err(|e| storage("materializing receipts", e))?;
            txn.open_table(SIGNATURES_TABLE)
                .map_err(|e| storage("materializing signatures", e))?;
            txn.commit()
                .map_err(|e| storage("committing initialization", e))?;
        }
        Ok(Self { db, path })
    }

    /// The chain file's path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Return the highest occupied position and its link hash, or the genesis position for an empty chain. This is the value an operator anchors to write-once storage under separate custody on the anchor cadence; nothing in this engine publishes that anchor, so an unanchored chain is evidence against an outsider only.
    ///
    /// # Errors
    /// Returns [`ReceiptError::Storage`] when redb cannot read the chain.
    pub fn head(&self) -> Result<(u64, [u8; 32]), ReceiptError> {
        use redb::ReadableTable as _;
        let txn = self
            .db
            .begin_read()
            .map_err(|e| storage("beginning head read", e))?;
        let table = txn
            .open_table(RECEIPTS_TABLE)
            .map_err(|e| storage("opening receipts", e))?;
        // The chain is never front-truncated and is retained for the life of
        // the deployment, so the head is read off the last key rather than by
        // walking every receipt: an append must not cost the chain's length.
        let Some((key, value)) = table.last().map_err(|e| storage("reading receipts", e))? else {
            return Ok((0, [0u8; 32]));
        };
        Ok((key.value(), value.value().hash()))
    }

    /// Append and sign a receipt, after checking any phase 2 target exists and is phase 1.
    ///
    /// # Errors
    /// Returns [`ReceiptError::NoSuchReceipt`] or [`ReceiptError::NotCompletable`] for an invalid completion target, and [`ReceiptError::Storage`] for redb faults.
    pub fn append(
        &self,
        draft: ReceiptDraft,
        signer: &dyn ReceiptSigner,
    ) -> Result<SignedReceipt, ReceiptError> {
        if let ReceiptKind::Phase2Completion { completes_seq } = draft.kind {
            let target = self
                .get(completes_seq)?
                .ok_or(ReceiptError::NoSuchReceipt { seq: completes_seq })?;
            if !matches!(target.receipt.kind, ReceiptKind::Phase1) {
                return Err(ReceiptError::NotCompletable { seq: completes_seq });
            }
        }
        let (prev_seq, prev) = self.head()?;
        let receipt = ErasureReceipt {
            seq: prev_seq + 1,
            prev,
            kind: draft.kind,
            namespace: draft.namespace,
            subject_bytes: draft.subject_bytes,
            spaces: draft.spaces,
            destroyed_key_ids: draft.destroyed_key_ids,
            destruction_seqs: draft.destruction_seqs,
            counts: draft.counts,
            issued_at_unix_ms: draft.issued_at_unix_ms,
            phase2_deadline_unix_ms: draft.phase2_deadline_unix_ms,
            not_reached_count: NOT_REACHED.len() as u32,
            not_reached_digest: not_reached_digest(),
            endpoints: draft.endpoints,
            endpoints_stated: draft.endpoints_stated,
            verifier: signer.verifier(),
        };
        let signature = signer.sign_receipt(&receipt.preimage());
        let txn = self
            .db
            .begin_write()
            .map_err(|e| storage("beginning append", e))?;
        {
            let mut receipts = txn
                .open_table(RECEIPTS_TABLE)
                .map_err(|e| storage("opening receipts", e))?;
            receipts
                .insert(receipt.seq, &receipt)
                .map_err(|e| storage("writing receipt", e))?;
            let mut signatures = txn
                .open_table(SIGNATURES_TABLE)
                .map_err(|e| storage("opening signatures", e))?;
            signatures
                .insert(receipt.seq, &signature)
                .map_err(|e| storage("writing signature", e))?;
        }
        txn.commit().map_err(|e| storage("committing receipt", e))?;
        Ok(SignedReceipt { receipt, signature })
    }

    /// Read one receipt, returning `Ok(None)` when nothing is filed at `seq`.
    ///
    /// # Errors
    /// Returns [`ReceiptError::Storage`] when redb cannot read the chain.
    pub fn get(&self, seq: u64) -> Result<Option<SignedReceipt>, ReceiptError> {
        let txn = self
            .db
            .begin_read()
            .map_err(|e| storage("beginning receipt read", e))?;
        let receipts = txn
            .open_table(RECEIPTS_TABLE)
            .map_err(|e| storage("opening receipts", e))?;
        let Some(receipt) = receipts
            .get(seq)
            .map_err(|e| storage("reading receipt", e))?
        else {
            return Ok(None);
        };
        let signatures = txn
            .open_table(SIGNATURES_TABLE)
            .map_err(|e| storage("opening signatures", e))?;
        let Some(signature) = signatures
            .get(seq)
            .map_err(|e| storage("reading signature", e))?
        else {
            return Err(ReceiptError::BadSignature { seq });
        };
        Ok(Some(SignedReceipt {
            receipt: receipt.value(),
            signature: signature.value(),
        }))
    }

    /// Find the phase 2 completion naming `phase1_seq`, if one has been appended.
    ///
    /// # Errors
    /// Returns [`ReceiptError::Storage`] when redb cannot scan the chain.
    pub fn completion_of(&self, phase1_seq: u64) -> Result<Option<SignedReceipt>, ReceiptError> {
        let (head, _) = self.head()?;
        for seq in phase1_seq.saturating_add(1)..=head {
            // Not a let-chain: this crate is not on Rust 2024.
            if let Some(receipt) = self.get(seq)? {
                if matches!(
                    receipt.receipt.kind,
                    ReceiptKind::Phase2Completion { completes_seq }
                        if completes_seq == phase1_seq
                ) {
                    return Ok(Some(receipt));
                }
            }
        }
        Ok(None)
    }

    /// Verify contiguity, links and signatures from genesis through the chain head.
    ///
    /// # Errors
    /// Returns [`ReceiptError::SeqMismatch`], [`ReceiptError::PrevMismatch`], [`ReceiptError::BadSignature`] or [`ReceiptError::Storage`] when the chain is not valid or cannot be read.
    pub fn verify_chain(
        &self,
        verifier: &[u8; SIGNING_SEED_LEN],
    ) -> Result<(u64, [u8; 32]), ReceiptError> {
        let (head, _) = self.head()?;
        let verifier = brain_crypto::LogVerifier::from_bytes(verifier)
            .map_err(|_| ReceiptError::BadSignature { seq: 0 })?;
        let mut prev = [0u8; 32];
        for seq in 1..=head {
            let signed = self.get(seq)?.ok_or(ReceiptError::SeqMismatch {
                expected: seq,
                found: head + 1,
            })?;
            if signed.receipt.seq != seq {
                return Err(ReceiptError::SeqMismatch {
                    expected: seq,
                    found: signed.receipt.seq,
                });
            }
            if signed.receipt.prev != prev {
                return Err(ReceiptError::PrevMismatch { seq });
            }
            // The destruction-log verifier must expose verify_bytes, for the same reason the signer must expose sign_bytes.
            verifier
                .verify_bytes(&signed.receipt.signing_preimage(), &signed.signature)
                .map_err(|_| ReceiptError::BadSignature { seq })?;
            prev = signed.receipt.hash();
        }
        Ok((head, prev))
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn draft(kind: ReceiptKind) -> ReceiptDraft {
        ReceiptDraft {
            kind,
            namespace: "ns".into(),
            subject_bytes: [1; 16],
            spaces: vec![[2; 16]],
            destroyed_key_ids: vec![[3; 32]],
            destruction_seqs: vec![7],
            counts: ErasureCounts::default(),
            issued_at_unix_ms: 10,
            phase2_deadline_unix_ms: 20,
            endpoints: vec![],
            endpoints_stated: true,
        }
    }
    /// The chain is signed by the destruction log's own signer, which is what makes a receipt evidence beside the proof it cites. A stub signature would leave `verify_chain` unexercised.
    fn log() -> (tempfile::TempDir, ReceiptLog, brain_crypto::LogSigner) {
        let dir = tempdir().unwrap();
        let log = ReceiptLog::open(dir.path().join(ERASURE_RECEIPTS_FILE)).unwrap();
        (
            dir,
            log,
            brain_crypto::LogSigner::from_seed(&[7u8; SIGNING_SEED_LEN]).unwrap(),
        )
    }

    #[test]
    fn a_receipt_names_the_classes_erasure_did_not_reach() {
        let (_d, log, signer) = log();
        let r = log
            .append(draft(ReceiptKind::Phase1), &signer)
            .unwrap()
            .receipt;
        assert_eq!(r.not_reached_count, 33);
        assert_eq!(r.not_reached_digest, not_reached_digest());
        let text = r.render();
        assert!(text.contains("every phase-body record in the WAL"));
        assert!(text.contains("a keystore backup older than a destruction"));
        assert!(text.contains("the endpoint's retention"));
        assert!(text.contains(
            "the resident search indexes: memory HNSW, entity HNSW, statement-question index, \
             HyPE pool and per-space graph cache"
        ));
        assert!(text.contains(
            "nothing until the indexes are rebuilt. An erased subject's plaintext vectors \
             remain in them until then."
        ));
        assert!(text.contains(
            "A recall with include_text=false can still return the memory's id and a similarity \
             score computed against its erased vector."
        ));
        assert!(
            text.contains("With include_text=true the refused text read fails the whole recall.")
        );
        assert!(text.contains(
            "The index snapshot carries the same plaintext vectors at rest; restarting does \
             not clear them"
        ));
        assert!(text.contains(
            "The entity vector row is unlinked from the B-tree at the same point, not overwritten."
        ));
        assert!(text.contains(
            "Its plaintext bytes remain in a freed page of the live database file until redb \
             reuses that page, which nothing in this engine forces."
        ));
        assert!(text.contains(
            "A file-level copy of the store taken after erasure can still contain the vector."
        ));
        assert!(text.contains(
            "In a pre-erasure snapshot or a post-erasure file-level copy, snapshot retention \
             and nothing else"
        ));
        // A disclosed hole renders with its cover, so a reader sees "nothing".
        assert!(text.contains("nothing. An Inactive space"));
        // The LLM cache is no longer a hole: its values and its address are
        // sealed under, and keyed by, the subject's own data key.
        assert!(!text.contains("LLM cache"));
    }
    #[test]
    fn not_reached_register_matches_receipt_stamp() {
        let (_d, log, signer) = log();
        let receipt = log
            .append(draft(ReceiptKind::Phase1), &signer)
            .unwrap()
            .receipt;
        let verifier = ReceiptSigner::verifier(&signer);
        assert_eq!(log.verify_chain(&verifier).unwrap().0, 1);
        assert_eq!(receipt.not_reached_count as usize, NOT_REACHED.len());
        assert_eq!(receipt.not_reached_digest, not_reached_digest());
        let postings = NOT_REACHED
            .iter()
            .find(|entry| entry.class.starts_with("lexical term postings"))
            .unwrap();
        assert!(postings.covered_by.contains("keyed term digests"));
        assert!(postings.covered_by.contains("snapshot set"));
        assert!(!postings
            .covered_by
            .contains("excluded from the snapshot set, so no backup"));
    }
    #[test]
    fn every_not_reached_entry_states_a_cover() {
        assert!(NOT_REACHED
            .iter()
            .all(|e| !e.class.is_empty() && !e.covered_by.is_empty()));
    }
    #[test]
    fn resident_buffers_disclose_plaintext_retention_without_claiming_zeroing() {
        for class in [
            "the pooled lexical writer's heap",
            "the resident decrypted view",
        ] {
            let entry = NOT_REACHED
                .iter()
                .find(|entry| entry.class == class)
                .unwrap();
            assert!(entry.covered_by.starts_with("not zeroed by erasure."));
            assert!(entry.covered_by.contains("holding process's lifetime"));
            assert!(entry
                .covered_by
                .contains("holding it can retain the plaintext until it exits"));
        }
        assert!(NOT_REACHED
            .iter()
            .all(|entry| !entry.covered_by.contains("zeroed at phase 1")));
    }
    #[test]
    fn the_register_digest_binds_the_enumeration_the_receipt_was_issued_under() {
        let full = render_not_reached();
        let mut shortened = full
            .lines()
            .take(NOT_REACHED.len() - 1)
            .collect::<Vec<_>>()
            .join("\n");
        shortened.push('\n');
        let mut bytes = DOMAIN_REGISTER.to_vec();
        bytes.extend_from_slice(full.as_bytes());
        let mut other = DOMAIN_REGISTER.to_vec();
        other.extend_from_slice(shortened.as_bytes());
        assert_eq!(not_reached_digest(), *blake3::hash(&bytes).as_bytes());
        assert_ne!(blake3::hash(&bytes), blake3::hash(&other));
    }
    #[test]
    fn a_receipt_chain_links_each_receipt_to_the_one_before_it() {
        let (_d, log, signer) = log();
        let one = log
            .append(draft(ReceiptKind::Phase1), &signer)
            .unwrap()
            .receipt;
        let two = log
            .append(draft(ReceiptKind::Phase1), &signer)
            .unwrap()
            .receipt;
        assert_eq!(one.prev, [0; 32]);
        assert_eq!(two.prev, one.hash());
    }
    /// A rewritten receipt is refused at the link, not at its own signature. The operator holds the signing key, so a rewrite can be re-signed and its own position verifies; the receipt after it names the hash of what was there, and that is what no re-signing repairs.
    #[test]
    fn a_rewritten_receipt_breaks_the_chain() {
        let (_d, log, signer) = log();
        let verifier = ReceiptSigner::verifier(&signer);
        let one = log
            .append(draft(ReceiptKind::Phase1), &signer)
            .unwrap()
            .receipt;
        let _ = log.append(draft(ReceiptKind::Phase1), &signer).unwrap();
        assert_eq!(log.verify_chain(&verifier).unwrap().0, 2);
        let mut rewritten = one.clone();
        rewritten.issued_at_unix_ms += 1;
        assert_ne!(rewritten.hash(), one.hash());
        let signature = signer.sign_bytes(&rewritten.signing_preimage());
        let txn = log.db.begin_write().unwrap();
        {
            let mut receipts = txn.open_table(RECEIPTS_TABLE).unwrap();
            receipts.insert(rewritten.seq, &rewritten).unwrap();
            let mut signatures = txn.open_table(SIGNATURES_TABLE).unwrap();
            signatures.insert(rewritten.seq, &signature).unwrap();
        }
        txn.commit().unwrap();
        assert!(matches!(
            log.verify_chain(&verifier),
            Err(ReceiptError::PrevMismatch { seq: 2 })
        ));
    }
    #[test]
    fn a_phase2_completion_is_an_appended_receipt_not_a_rewrite() {
        let (_d, log, signer) = log();
        let one = log
            .append(draft(ReceiptKind::Phase1), &signer)
            .unwrap()
            .receipt;
        let completion = log
            .append(
                draft(ReceiptKind::Phase2Completion { completes_seq: 1 }),
                &signer,
            )
            .unwrap();
        assert_eq!(log.get(1).unwrap().unwrap().receipt, one);
        assert_eq!(log.completion_of(1).unwrap().unwrap(), completion);
    }
    #[test]
    fn a_completion_that_names_no_receipt_is_refused() {
        let (_d, log, signer) = log();
        assert!(matches!(
            log.append(
                draft(ReceiptKind::Phase2Completion { completes_seq: 9 }),
                &signer
            ),
            Err(ReceiptError::NoSuchReceipt { seq: 9 })
        ));
    }
    #[test]
    fn a_completion_cannot_complete_a_completion() {
        let (_d, log, signer) = log();
        log.append(draft(ReceiptKind::Phase1), &signer).unwrap();
        log.append(
            draft(ReceiptKind::Phase2Completion { completes_seq: 1 }),
            &signer,
        )
        .unwrap();
        assert!(matches!(
            log.append(
                draft(ReceiptKind::Phase2Completion { completes_seq: 2 }),
                &signer
            ),
            Err(ReceiptError::NotCompletable { seq: 2 })
        ));
    }
    #[test]
    fn a_chain_file_at_another_format_is_refused_not_migrated() {
        let dir = tempdir().unwrap();
        let path = dir.path().join("x.redb");
        {
            let _ = ReceiptLog::open(&path).unwrap();
        }
        {
            let db = redb::Database::open(&path).unwrap();
            let txn = db.begin_write().unwrap();
            {
                let mut meta = txn.open_table(RECEIPT_META_TABLE).unwrap();
                meta.insert(RECEIPT_FORMAT_KEY, &99).unwrap();
            }
            txn.commit().unwrap();
        }
        assert!(matches!(
            ReceiptLog::open(&path),
            Err(ReceiptError::Format { found: 99, .. })
        ));
    }
    #[test]
    fn an_absent_receipt_reads_as_nothing_filed_here() {
        let (_d, log, _signer) = log();
        assert_eq!(log.get(7).unwrap(), None);
    }
    #[test]
    fn an_unstated_endpoint_set_does_not_render_as_none() {
        let (_d, log, signer) = log();
        let mut d = draft(ReceiptKind::Phase1);
        d.endpoints_stated = false;
        let text = log.append(d, &signer).unwrap().receipt.render();
        assert!(text.contains("provider endpoints: not stated"));
        assert!(!text.contains("provider endpoints: none"), "an unstated endpoint set must not render as an empty one: nobody told the receipt, which is a different claim from no endpoint holding a copy");
    }
    /// The chain's page cache is the one redb enforces: a cache far below
    /// the workload evicts, and the same workload at redb's default does not.
    #[test]
    fn the_configured_cache_is_the_one_redb_enforces() {
        use crate::page_cache::eviction_probe;
        const TINY: usize = 64 * 1024;
        const WORKLOAD: u64 = 2 * 1024 * 1024;
        let dir = tempdir().unwrap();
        let log =
            ReceiptLog::open_with_cache(dir.path().join(ERASURE_RECEIPTS_FILE), TINY).unwrap();
        assert_eq!(
            eviction_probe::control_evictions(&dir.path().join("control.redb"), WORKLOAD),
            0
        );
        assert!(eviction_probe::evictions_after_writing(&log.db, WORKLOAD) > 0);
    }

    /// `open` passes [`ReceiptLog::CACHE_BYTES`]: a workload eight times that
    /// size evicts through it.
    #[test]
    fn open_runs_with_the_documented_cache() {
        use crate::page_cache::eviction_probe;
        const { assert!(ReceiptLog::CACHE_BYTES < 1024 * 1024 * 1024) };
        let (dir, log, _signer) = log();
        let workload = 8 * ReceiptLog::CACHE_BYTES as u64;
        assert_eq!(
            eviction_probe::control_evictions(&dir.path().join("control.redb"), workload),
            0
        );
        assert!(eviction_probe::evictions_after_writing(&log.db, workload) > 0);
    }

    #[test]
    fn the_head_of_an_empty_chain_is_the_genesis_position() {
        let (_d, log, _signer) = log();
        assert_eq!(log.head().unwrap(), (0, [0; 32]));
    }
}
