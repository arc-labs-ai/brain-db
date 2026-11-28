//! The credential store's sealed-payload format, and the three causes it
//! separates.
//!
//! `brain_crypto::sealed::Binding` authenticates a structural kind tag that
//! leads its encoding, so the AEAD associated data of every sealed credential
//! is a function of the binding's format. Change the format and every stored
//! row fails to open — and `CryptoError::OpenFailed` is deliberately coarse,
//! so without a stored format version that whole-store break reports itself,
//! once per row, as something that looks exactly like the wrong key being
//! loaded or a tampered row.
//!
//! The store therefore carries a sealed-payload format stamp and refuses at
//! open, the way the keystore refuses a state file from another
//! `STATE_FORMAT`. These tests hold that refusal to the three things §13a
//! asks of a degraded mode: it exists, it names its cause, and a client can
//! branch on it.

#![cfg(not(miri))]

use std::path::Path;

use brain_crypto::{generate_kek, Binding, CryptoError, KeyRing};
use brain_metadata::llm_credential::{
    llm_credential_open, llm_credential_put, CredentialWrite, LlmCredentialDb, LlmCredentialError,
};
use brain_metadata::storage_version::{
    CURRENT_SEALED_FORMAT, SCHEMA_META_TABLE, SEALED_FORMAT_KEY,
};

/// A sealed-format stamp one below the current binding.
///
/// Nothing writes this: the stamp a store is created with is always the
/// current format. A store carrying it has been tampered with, or was
/// stamped by a build whose binding this one no longer reads. Defined
/// against the current format so these tests keep meaning "older" if the
/// binding ever moves forward again.
const OLDER_THAN_CURRENT: u32 = CURRENT_SEALED_FORMAT - 1;

use brain_metadata::tables::llm_credential::{
    CredentialPurpose, ProviderKind, LLM_CREDENTIALS_TABLE,
};
use brain_metadata::tables::scope::{DeclScope, SPACE_BASE};
use redb::{ReadableDatabase, ReadableTable};

const NS: &str = "acme";
const KEK_ID: u32 = 1;
const OTHER_KEK_ID: u32 = 2;
const NOW: u64 = 1_700_000_000_000_000_000;
const CHAT: CredentialPurpose = CredentialPurpose::Chat;
const SECRET: &str = "sk-tenant-chat-key";

/// A store holding one chat credential sealed under `ring`.
fn store_with_one_credential(path: &Path, ring: &KeyRing) {
    let mut db = LlmCredentialDb::open(path).expect("a fresh store opens");
    let wtxn = db.write_txn().unwrap();
    llm_credential_put(
        &wtxn,
        ring,
        DeclScope::base(NS),
        CredentialWrite {
            purpose: CHAT,
            kind: ProviderKind::OpenAi,
            provider: "openai",
            base_url: "https://api.openai.example/v1",
            model: "gpt-4.1-mini",
            api_key: SECRET,
        },
        NOW,
    )
    .unwrap();
    wtxn.commit().unwrap();
}

fn ring(id: u32) -> KeyRing {
    KeyRing::new(id, generate_kek().unwrap().as_ref()).unwrap()
}

/// Write the sealed-payload stamp a store carries, without touching a row.
///
/// This is the one state no supported code path produces — rows sealed under
/// one format, a stamp naming another — and it is the state the refusal has
/// to be proved against. Nothing in the write path may do this: the stamp
/// describes ciphertext already on disk, so rewriting it would claim payloads
/// open that cannot.
fn force_stamp(path: &Path, version: Option<u32>) {
    let db = redb::Database::create(path).unwrap();
    let wtxn = db.begin_write().unwrap();
    {
        let mut t = wtxn.open_table(SCHEMA_META_TABLE).unwrap();
        match version {
            Some(v) => {
                t.insert(SEALED_FORMAT_KEY, &v).unwrap();
            }
            None => {
                t.remove(SEALED_FORMAT_KEY).unwrap();
            }
        }
    }
    wtxn.commit().unwrap();
}

/// Flip one bit of a stored credential's ciphertext, leaving every plaintext
/// column and the `kek_id` exactly as they were.
fn tamper_with_the_only_row(path: &Path) {
    let db = redb::Database::create(path).unwrap();
    let wtxn = db.begin_write().unwrap();
    {
        let mut t = wtxn.open_table(LLM_CREDENTIALS_TABLE).unwrap();
        let key = (NS, SPACE_BASE, CHAT.as_u8());
        let mut row = t.get(&key).unwrap().expect("the row just written").value();
        row.sealed.ciphertext[0] ^= 0x01;
        t.insert(&key, &row).unwrap();
    }
    wtxn.commit().unwrap();
}

// ---------------------------------------------------------------------------
// The version is stored, and a fresh store carries the current one.
// ---------------------------------------------------------------------------

/// A store this build created is stamped, so the next open has something to
/// check rather than a convention to assume.
#[test]
fn a_fresh_credential_store_records_the_sealed_format_it_seals_under() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("llm_credentials.redb");
    store_with_one_credential(&path, &ring(KEK_ID));

    let db = redb::Database::create(&path).unwrap();
    let rtxn = db.begin_read().unwrap();
    let t = rtxn.open_table(SCHEMA_META_TABLE).unwrap();
    assert_eq!(
        t.get(SEALED_FORMAT_KEY).unwrap().map(|v| v.value()),
        Some(CURRENT_SEALED_FORMAT),
        "a store with no stamp cannot be told from one sealed under an older binding"
    );
}

/// The ordinary case, so the gate is proved to be a gate and not a wall.
#[test]
fn a_current_format_credential_still_opens() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("llm_credentials.redb");
    let r = ring(KEK_ID);
    store_with_one_credential(&path, &r);

    let db = LlmCredentialDb::open(&path).expect("a current-format store opens");
    let rtxn = db.read_txn().unwrap();
    let (_, key) = llm_credential_open(&rtxn, &r, NS, SPACE_BASE, CHAT)
        .unwrap()
        .expect("the credential resolves");
    assert_eq!(String::from_utf8(key.to_vec()).unwrap(), SECRET);
}

// ---------------------------------------------------------------------------
// Refusal at open, naming the format.
// ---------------------------------------------------------------------------

/// A store whose credentials were sealed before the binding gained its tag is
/// refused at open, and the error names the format mismatch — not a key, not
/// a row.
#[test]
fn a_store_sealed_under_the_previous_binding_is_refused_at_open() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("llm_credentials.redb");
    store_with_one_credential(&path, &ring(KEK_ID));
    force_stamp(&path, Some(OLDER_THAN_CURRENT));

    let err = LlmCredentialDb::open(&path).expect_err("a stale sealed format must not open");
    match err {
        LlmCredentialError::SealedFormat { found, current, .. } => {
            assert_eq!(found, OLDER_THAN_CURRENT);
            assert_eq!(current, CURRENT_SEALED_FORMAT);
            let rendered = err.to_string();
            assert!(
                rendered.contains("sealed-payload format"),
                "the message must name the format as the cause: {rendered}"
            );
            assert!(
                rendered.contains("neither a wrong key nor a tampered row"),
                "the message must rule out the two causes it is confused with: {rendered}"
            );
        }
        other => panic!("expected SealedFormat, got {other:?}"),
    }
}

/// The stamp is written before any credential is sealed, so a store holding
/// sealed credentials without one was interrupted between its first seal and
/// its stamp. It is refused as unstamped rather than read as a missing row.
#[test]
fn a_credential_store_with_no_stamp_is_refused_as_unstamped() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("llm_credentials.redb");
    store_with_one_credential(&path, &ring(KEK_ID));
    force_stamp(&path, None);

    assert!(
        matches!(
            LlmCredentialDb::open(&path),
            Err(LlmCredentialError::SealedFormatUnstamped { .. })
        ),
        "an unstamped store holding sealed rows was sealed before the stamp existed"
    );
}

/// A store sealed by a newer build is refused too, in the same place. The
/// break is symmetric: this build cannot construct the binding that one used.
#[test]
fn a_store_sealed_under_a_later_binding_is_also_refused_at_open() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("llm_credentials.redb");
    store_with_one_credential(&path, &ring(KEK_ID));
    force_stamp(&path, Some(CURRENT_SEALED_FORMAT + 1));

    assert!(matches!(
        LlmCredentialDb::open(&path),
        Err(LlmCredentialError::SealedFormat { .. })
    ));
}

// ---------------------------------------------------------------------------
// The refusal precedes every per-row decryption.
// ---------------------------------------------------------------------------

/// The refusal is a property of the stamp, so it does not depend on which row
/// a reader reaches first.
///
/// Three stores with the same stale stamp refuse identically: one holding no
/// credential at all, one holding a single credential, and one holding four
/// across two namespaces and both purposes. If the check were per row, the
/// empty store would open and the others would differ by scan order.
#[test]
fn the_sealed_format_refusal_does_not_depend_on_which_row_is_read_first() {
    let dir = tempfile::tempdir().unwrap();
    let r = ring(KEK_ID);

    // Empty: no row exists to fail, and the store is still refused.
    let empty = dir.path().join("empty.redb");
    {
        let _ = LlmCredentialDb::open(&empty).unwrap();
    }
    force_stamp(&empty, Some(OLDER_THAN_CURRENT));
    assert!(matches!(
        LlmCredentialDb::open(&empty),
        Err(LlmCredentialError::SealedFormat { .. })
    ));

    // One row.
    let one = dir.path().join("one.redb");
    store_with_one_credential(&one, &r);
    force_stamp(&one, Some(OLDER_THAN_CURRENT));
    assert!(matches!(
        LlmCredentialDb::open(&one),
        Err(LlmCredentialError::SealedFormat { .. })
    ));

    // Several rows, in two namespaces and both purposes.
    let many = dir.path().join("many.redb");
    {
        let mut db = LlmCredentialDb::open(&many).unwrap();
        for ns in ["acme", "globex"] {
            for purpose in [CredentialPurpose::Chat, CredentialPurpose::Embedding] {
                let wtxn = db.write_txn().unwrap();
                llm_credential_put(
                    &wtxn,
                    &r,
                    DeclScope::base(ns),
                    CredentialWrite {
                        purpose,
                        kind: ProviderKind::OpenAi,
                        provider: "openai",
                        base_url: "https://api.openai.example/v1",
                        model: "gpt-4.1-mini",
                        api_key: SECRET,
                    },
                    NOW,
                )
                .unwrap();
                wtxn.commit().unwrap();
            }
        }
    }
    force_stamp(&many, Some(OLDER_THAN_CURRENT));
    assert!(matches!(
        LlmCredentialDb::open(&many),
        Err(LlmCredentialError::SealedFormat { .. })
    ));
}

/// Every row in the refused store would have opened cleanly under its own
/// key, which is how we know the refusal came from the stamp and not from a
/// failed decryption.
///
/// `LlmCredentialDb::open` takes no key ring, so it holds no material to
/// decrypt with; this proves the rows it refused were not the reason.
#[test]
fn the_refused_store_holds_rows_that_open_perfectly_well() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("llm_credentials.redb");
    let r = ring(KEK_ID);
    store_with_one_credential(&path, &r);

    // The row opens under the current binding, right now.
    let db = redb::Database::create(&path).unwrap();
    let rtxn = db.begin_read().unwrap();
    let row = rtxn
        .open_table(LLM_CREDENTIALS_TABLE)
        .unwrap()
        .get(&(NS, SPACE_BASE, CHAT.as_u8()))
        .unwrap()
        .expect("the row just written")
        .value();
    let opened = r
        .open(
            &row.sealed,
            Binding::credential(NS, &row.provider, CHAT.as_str()),
        )
        .expect("the stored row is intact and opens under its own key");
    assert_eq!(String::from_utf8(opened.to_vec()).unwrap(), SECRET);
    drop(rtxn);
    drop(db);

    // Stamp a stale format and the store is refused anyway.
    force_stamp(&path, Some(OLDER_THAN_CURRENT));
    assert!(matches!(
        LlmCredentialDb::open(&path),
        Err(LlmCredentialError::SealedFormat { .. })
    ));
}

// ---------------------------------------------------------------------------
// Three causes, three branchable errors.
// ---------------------------------------------------------------------------

/// The point of the whole change: a stale sealed format, a key the ring does
/// not hold, and a tampered row are three different errors a client can
/// branch on.
///
/// Before the stamp existed, the first collapsed into the third — `OpenFailed`
/// per row, which §13a calls a worse bug than the fault because it sends the
/// reader looking in the wrong place.
#[test]
fn a_stale_format_a_wrong_key_and_a_tampered_row_are_three_branchable_errors() {
    let dir = tempfile::tempdir().unwrap();

    // Cause 1 — the store's sealed format predates the current binding.
    let stale = dir.path().join("stale-format.redb");
    store_with_one_credential(&stale, &ring(KEK_ID));
    force_stamp(&stale, Some(OLDER_THAN_CURRENT));
    let format_err = LlmCredentialDb::open(&stale).expect_err("refused at open");
    assert!(
        matches!(format_err, LlmCredentialError::SealedFormat { .. }),
        "got {format_err:?}"
    );

    // Cause 2 — the key-encryption key that sealed the row is not loaded.
    let wrong_key = dir.path().join("wrong-key.redb");
    store_with_one_credential(&wrong_key, &ring(KEK_ID));
    let other_ring = ring(OTHER_KEK_ID);
    let db = LlmCredentialDb::open(&wrong_key).expect("the store itself is current-format");
    let rtxn = db.read_txn().unwrap();
    let key_err = llm_credential_open(&rtxn, &other_ring, NS, SPACE_BASE, CHAT)
        .expect_err("a ring without the sealing key cannot open the row");
    assert!(
        matches!(
            key_err,
            LlmCredentialError::Sealed(CryptoError::UnknownKekId(KEK_ID))
        ),
        "got {key_err:?}"
    );
    drop(rtxn);
    drop(db);

    // Cause 3 — the row does not authenticate under the key it names.
    let tampered = dir.path().join("tampered.redb");
    let r = ring(KEK_ID);
    store_with_one_credential(&tampered, &r);
    tamper_with_the_only_row(&tampered);
    let db = LlmCredentialDb::open(&tampered).expect("the store itself is current-format");
    let rtxn = db.read_txn().unwrap();
    let row_err = llm_credential_open(&rtxn, &r, NS, SPACE_BASE, CHAT)
        .expect_err("a tampered ciphertext cannot open");
    assert!(
        matches!(row_err, LlmCredentialError::Sealed(CryptoError::OpenFailed)),
        "got {row_err:?}"
    );

    // The three discriminants are three, not two.
    let rendered = [
        format_err.to_string(),
        key_err.to_string(),
        row_err.to_string(),
    ];
    assert_ne!(rendered[0], rendered[1]);
    assert_ne!(rendered[1], rendered[2]);
    assert_ne!(rendered[0], rendered[2]);
}

/// What stays coarse, stated rather than discovered.
///
/// §13a asks that a stale format be distinguishable from a wrong key and from
/// tampering. It does not ask for a wrong key and tampering to be
/// distinguishable from each other, and `brain_crypto::sealed` refuses to
/// make them so on purpose: the distinction would answer questions about data
/// the caller is not entitled to. So wrong key *material* under a
/// key-encryption key id the ring does hold is `OpenFailed`, exactly as a
/// tampered row is — and neither is the format error.
#[test]
fn wrong_key_material_under_a_loaded_id_stays_indistinguishable_from_tampering() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("llm_credentials.redb");
    store_with_one_credential(&path, &ring(KEK_ID));

    // A different key under the *same* id: the row names a loaded id, and the
    // open fails without saying why.
    let impostor = ring(KEK_ID);
    let db = LlmCredentialDb::open(&path).expect("the store is current-format");
    let rtxn = db.read_txn().unwrap();
    let err = llm_credential_open(&rtxn, &impostor, NS, SPACE_BASE, CHAT)
        .expect_err("different key material cannot open the row");
    assert!(
        matches!(err, LlmCredentialError::Sealed(CryptoError::OpenFailed)),
        "got {err:?}"
    );
    assert!(
        !matches!(err, LlmCredentialError::SealedFormat { .. }),
        "a key problem must never present as a store format problem"
    );
}
