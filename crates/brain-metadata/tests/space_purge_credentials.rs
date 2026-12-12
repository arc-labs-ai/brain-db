#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use brain_core::NamespaceId;
    use brain_crypto::{generate_kek, KeyRing};
    use brain_metadata::llm_credential::{
        llm_credential_get_exact, llm_credential_open, llm_credential_put, CredentialWrite,
        LlmCredentialDb,
    };
    use brain_metadata::namespace::namespace_intern_or_get;
    use brain_metadata::tables::llm_credential::{
        CredentialPurpose, ProviderKind, LLM_CREDENTIALS_TABLE,
    };
    use brain_metadata::tables::scope::{DeclScope, SPACE_BASE};
    use brain_metadata::{
        space_create, space_get, space_purge, InMemorySpaceKeys, MetadataDb, RefuseSpaceKeys,
        SpaceKeyError, SpacePurgeError, SpacePurgeReport,
    };
    use brain_storage::{NamespacePaths, NamespaceUuid};

    const NAMESPACE: &str = "acme";
    const SPACE: [u8; 16] = [1; 16];
    const SIBLING: [u8; 16] = [2; 16];
    const ABSENT: [u8; 16] = [3; 16];
    const NOW: u64 = 1_700_000_000_000_000_000;
    const PURPOSES: [CredentialPurpose; 2] =
        [CredentialPurpose::Chat, CredentialPurpose::Embedding];

    struct NamespaceStore {
        metadata: MetadataDb,
        credentials: LlmCredentialDb,
        ring: KeyRing,
        namespace: NamespaceId,
        _directory: tempfile::TempDir,
    }

    impl NamespaceStore {
        fn new() -> Self {
            let directory = tempfile::tempdir().unwrap();
            let paths = NamespacePaths::at(directory.path(), NamespaceUuid::allocate());
            std::fs::create_dir_all(paths.root()).unwrap();
            let metadata = MetadataDb::open(paths.metadata_db())
                .unwrap()
                .with_space_keys(Arc::new(InMemorySpaceKeys::new()));
            let credentials = LlmCredentialDb::open(paths.llm_credentials_db()).unwrap();
            assert_ne!(metadata.path(), credentials.path());
            let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
            let wtxn = metadata.write_txn().unwrap();
            let namespace = namespace_intern_or_get(&wtxn, NAMESPACE, NOW).unwrap();
            for (space, name) in [(SPACE, "app"), (SIBLING, "sibling")] {
                space_create(
                    &wtxn,
                    metadata.space_keys(),
                    namespace.raw(),
                    space,
                    name.to_owned(),
                    NOW,
                    None,
                )
                .unwrap();
            }
            wtxn.commit().unwrap();
            Self {
                metadata,
                credentials,
                ring,
                namespace,
                _directory: directory,
            }
        }

        fn register(&mut self, scope: DeclScope<'_>, purpose: CredentialPurpose, secret: &str) {
            let wtxn = self.credentials.write_txn().unwrap();
            let status = llm_credential_put(
                &wtxn,
                &self.ring,
                scope,
                CredentialWrite {
                    purpose,
                    kind: ProviderKind::OpenAi,
                    provider: "tenant-provider",
                    base_url: "https://provider.example/v1",
                    model: "tenant-model",
                    api_key: secret,
                },
                NOW,
            )
            .unwrap();
            assert_eq!(status.space, scope.space_id());
            assert_eq!(status.purpose, purpose);
            wtxn.commit().unwrap();
        }

        fn assert_opened(
            &self,
            space: [u8; 16],
            purpose: CredentialPurpose,
            registered_at: [u8; 16],
            secret: &str,
        ) {
            let rtxn = self.credentials.read_txn().unwrap();
            let (status, opened) =
                llm_credential_open(&rtxn, &self.ring, NAMESPACE, space, purpose)
                    .unwrap()
                    .expect("a registered credential resolves");
            assert_eq!(status.space, registered_at);
            assert_eq!(status.purpose, purpose);
            assert_eq!(opened.as_slice(), secret.as_bytes());
        }

        fn purge(&mut self, space: [u8; 16]) -> SpacePurgeReport {
            let wtxn = self.metadata.statement_write_txn().unwrap();
            let report = space_purge(
                &wtxn,
                None,
                self.metadata.space_keys(),
                Some(&mut self.credentials),
                self.namespace.raw(),
                DeclScope::space(NAMESPACE, space),
                NOW / 1_000_000,
            )
            .unwrap();
            wtxn.commit().unwrap();
            report
        }
    }

    #[test]
    fn purging_a_space_removes_its_credentials_from_the_credentials_file() {
        let mut store = NamespaceStore::new();
        for purpose in PURPOSES {
            store.register(DeclScope::base(NAMESPACE), purpose, "sk-namespace");
            store.register(DeclScope::space(NAMESPACE, SPACE), purpose, "sk-space");
            store.register(DeclScope::space(NAMESPACE, SIBLING), purpose, "sk-sibling");
            store.assert_opened(SPACE, purpose, SPACE, "sk-space");
        }

        let report = store.purge(SPACE);
        assert!(report.existed);
        let rtxn = store.metadata.read_txn().unwrap();
        assert_eq!(
            space_get(&rtxn, store.namespace.raw(), SPACE).unwrap(),
            None
        );
        assert_eq!(
            space_get(&rtxn, store.namespace.raw(), SIBLING)
                .unwrap()
                .unwrap()
                .space_string,
            "sibling"
        );

        let rtxn = store.credentials.read_txn().unwrap();
        for purpose in PURPOSES {
            assert_eq!(
                llm_credential_get_exact(&rtxn, DeclScope::space(NAMESPACE, SPACE), purpose)
                    .unwrap(),
                None,
                "a purged space must own no credential in llm_credentials.redb"
            );
            store.assert_opened(SPACE, purpose, SPACE_BASE, "sk-namespace");
            store.assert_opened(SPACE_BASE, purpose, SPACE_BASE, "sk-namespace");
            store.assert_opened(SIBLING, purpose, SIBLING, "sk-sibling");
        }

        let rtxn = store.metadata.read_txn().unwrap();
        assert!(matches!(
            rtxn.open_table(LLM_CREDENTIALS_TABLE),
            Err(redb::TableError::TableDoesNotExist(name)) if name == "provider_credentials"
        ));

        assert_eq!(store.purge(SPACE), SpacePurgeReport::default());
    }

    #[test]
    fn purging_an_absent_space_preserves_its_registered_credentials() {
        let mut store = NamespaceStore::new();
        store.register(
            DeclScope::space(NAMESPACE, ABSENT),
            CredentialPurpose::Embedding,
            "sk-absent",
        );

        assert_eq!(store.purge(ABSENT), SpacePurgeReport::default());
        store.assert_opened(ABSENT, CredentialPurpose::Embedding, ABSENT, "sk-absent");
    }

    #[test]
    fn refusing_key_destruction_preserves_the_space_and_its_credentials() {
        let mut store = NamespaceStore::new();
        store.register(
            DeclScope::space(NAMESPACE, SPACE),
            CredentialPurpose::Embedding,
            "sk-space",
        );

        let wtxn = store.metadata.statement_write_txn().unwrap();
        let result = space_purge(
            &wtxn,
            None,
            &RefuseSpaceKeys,
            Some(&mut store.credentials),
            store.namespace.raw(),
            DeclScope::space(NAMESPACE, SPACE),
            NOW / 1_000_000,
        );
        assert!(matches!(
            result,
            Err(SpacePurgeError::SpaceKey(SpaceKeyError::NoKeyMaterial))
        ));
        drop(wtxn);

        let rtxn = store.metadata.read_txn().unwrap();
        assert_eq!(
            space_get(&rtxn, store.namespace.raw(), SPACE)
                .unwrap()
                .unwrap()
                .space_string,
            "app"
        );
        store.assert_opened(SPACE, CredentialPurpose::Embedding, SPACE, "sk-space");
    }
}
