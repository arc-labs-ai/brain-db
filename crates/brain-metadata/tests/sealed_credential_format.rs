//! Credential authentication and typed store admission.

#![cfg(not(miri))]

use std::path::Path;

use brain_crypto::{generate_kek, CryptoError, KeyRing};
use brain_metadata::llm_credential::{
    llm_credential_open, llm_credential_put, CredentialWrite, LlmCredentialDb, LlmCredentialError,
};
use brain_metadata::tables::llm_credential::{
    CredentialPurpose, ProviderKind, LLM_CREDENTIALS_TABLE,
};
use brain_metadata::tables::scope::{DeclScope, SPACE_BASE};

use redb::ReadableTable;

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

#[test]
fn a_credential_opens_after_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("llm_credentials.redb");
    let r = ring(KEK_ID);
    store_with_one_credential(&path, &r);

    let db = LlmCredentialDb::open(&path).unwrap();
    let rtxn = db.read_txn().unwrap();
    let (_, key) = llm_credential_open(&rtxn, &r, NS, SPACE_BASE, CHAT)
        .unwrap()
        .expect("the credential resolves");
    assert_eq!(String::from_utf8(key.to_vec()).unwrap(), SECRET);
}

#[test]
fn unknown_key_id_and_tampering_have_distinct_errors() {
    let dir = tempfile::tempdir().unwrap();
    // Cause 2 — the key-encryption key that sealed the row is not loaded.
    let wrong_key = dir.path().join("wrong-key.redb");
    store_with_one_credential(&wrong_key, &ring(KEK_ID));
    let other_ring = ring(OTHER_KEK_ID);
    let db = LlmCredentialDb::open(&wrong_key).unwrap();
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
    let db = LlmCredentialDb::open(&tampered).unwrap();
    let rtxn = db.read_txn().unwrap();
    let row_err = llm_credential_open(&rtxn, &r, NS, SPACE_BASE, CHAT)
        .expect_err("a tampered ciphertext cannot open");
    assert!(
        matches!(row_err, LlmCredentialError::Sealed(CryptoError::OpenFailed)),
        "got {row_err:?}"
    );
}

#[test]
fn a_truncated_store_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("llm_credentials.redb");
    store_with_one_credential(&path, &ring(KEK_ID));
    std::fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(8)
        .unwrap();
    assert!(LlmCredentialDb::open(&path).is_err());
}
