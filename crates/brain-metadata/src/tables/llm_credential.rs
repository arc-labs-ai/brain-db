//! Tenant provider credentials.
//!
//! [`LLM_CREDENTIALS_TABLE`] — `(namespace, space, purpose) -> LlmCredentialRow`.
//!
//! Brain calls a provider for two unrelated reasons, and under
//! bring-your-own-key both bill to the tenant's own provider account:
//! extraction and HyPE call a chat model, and encoding calls an embedding
//! model. This table is where a tenant's keys live, sealed, so that a
//! deployment can run either without an operator ever configuring a key of
//! their own.
//!
//! `space` is the scope the credential was registered AT: [`SPACE_BASE`] for
//! one key covering the whole namespace, a real space to give one team or app
//! its own. Resolution walks narrowest-first, so a space with no key of its
//! own uses the namespace's. This matches how schema declarations resolve, so
//! a tenant who has learned one scoping rule already knows this one.
//!
//! `purpose` is what the key may be spent on. It is part of the key rather
//! than a field on the row because a tenant holds one credential per purpose
//! per scope: without it, registering an embedding key would silently replace
//! the chat key the same tenant's derivation stages depend on.
//!
//! [`SPACE_BASE`]: crate::tables::scope::SPACE_BASE

use brain_crypto::SealedSecret;
use redb::TableDefinition;

use crate::impl_redb_rkyv_value;

/// What a registered key may be spent on.
///
/// The discriminant is the stored key component and travels on the wire, so
/// it is fixed here rather than derived from declaration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum CredentialPurpose {
    /// Chat completion: the extraction tier and HyPE.
    Chat = 0,
    /// Embedding: the vector every write and every semantic read is ranked
    /// by. The tenant chooses the key, never the model — the model, its width
    /// and its vector space come from the deployment's embedding configuration,
    /// because one shard's HNSW indexes hold vectors from exactly one model.
    Embedding = 1,
}

impl CredentialPurpose {
    /// The stored and wire form.
    #[must_use]
    pub const fn as_u8(self) -> u8 {
        self as u8
    }

    /// The authenticated string the seal binds against. Distinct from the
    /// numeric form on purpose: the binding is read in crypto errors and in
    /// operator logs, where a bare integer says nothing.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chat => "chat",
            Self::Embedding => "embedding",
        }
    }

    /// The purpose a stored or received discriminant names, or `None` for a
    /// value this build does not serve.
    #[must_use]
    pub const fn from_u8(raw: u8) -> Option<Self> {
        match raw {
            0 => Some(Self::Chat),
            1 => Some(Self::Embedding),
            _ => None,
        }
    }
}

/// The wire dialect decides how a request is framed and how the credential is
/// presented, and nothing else. A tenant on the OpenAI dialect may be reaching
/// OpenAI, an Azure deployment, a VPC proxy or a local engine. The discriminant
/// is the archived form.
#[derive(
    rkyv::Archive,
    rkyv::Serialize,
    rkyv::Deserialize,
    Debug,
    Clone,
    Copy,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
)]
#[repr(u8)]
pub enum ProviderKind {
    OpenAi = 0,
    Anthropic = 1,
}

impl ProviderKind {
    /// The exact wire name for this request dialect.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
        }
    }

    /// The dialect named by an exact wire name, or `None` for an unknown name.
    #[must_use]
    pub fn from_wire_name(name: &str) -> Option<Self> {
        match name {
            "openai" => Some(Self::OpenAi),
            "anthropic" => Some(Self::Anthropic),
            _ => None,
        }
    }
}

pub const LLM_CREDENTIALS_TABLE: TableDefinition<'static, (&str, [u8; 16], u8), LlmCredentialRow> =
    TableDefinition::new("provider_credentials");

/// One tenant's registered provider key, for one purpose.
///
/// Everything here except [`Self::sealed`] is safe to show an operator: the
/// row answers "which key is installed" without the key being readable again.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Clone, PartialEq, Eq)]
pub struct LlmCredentialRow {
    /// The wire dialect this endpoint speaks.
    pub kind: ProviderKind,
    /// The tenant's own label for this credential, shown back to them and
    /// authenticated into the seal.
    pub provider: String,
    /// Everything a request path is appended to. The row carries this so a
    /// tenant is onboarded without a deployment restart.
    pub base_url: String,
    /// Model the work runs on, so it is always billed to something the key
    /// can actually pay for. A chat credential carries the model the tenant
    /// registered for. An embedding credential carries the model fixed by the
    /// deployment's embedding configuration, never supplied by the tenant.
    pub model: String,
    /// The provider key, sealed against this row's namespace, provider and
    /// purpose.
    pub sealed: SealedSecret,
    /// Display-safe tail of the key, so a dashboard can show which key is
    /// installed. Never reconstructable into the original.
    pub fingerprint: String,
    /// When the credential was registered.
    pub created_at_unix_nanos: u64,
}

impl LlmCredentialRow {
    /// Replace the model while retaining the registered endpoint and seal.
    #[must_use]
    pub fn with_model(mut self, model: &str) -> Self {
        self.model = model.to_owned();
        self
    }
}

/// Prints shape only, so a credential row cannot put tenant key material into
/// a log line.
impl std::fmt::Debug for LlmCredentialRow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlmCredentialRow")
            .field("kind", &self.kind)
            .field("provider", &self.provider)
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("fingerprint", &self.fingerprint)
            .field("created_at_unix_nanos", &self.created_at_unix_nanos)
            .finish_non_exhaustive()
    }
}

impl_redb_rkyv_value!(LlmCredentialRow, "brain_metadata::LlmCredentialRow");

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_purpose_round_trips_through_its_stored_form() {
        for p in [CredentialPurpose::Chat, CredentialPurpose::Embedding] {
            assert_eq!(CredentialPurpose::from_u8(p.as_u8()), Some(p));
        }
    }

    #[test]
    fn purposes_do_not_share_a_discriminant_or_a_binding_string() {
        assert_ne!(
            CredentialPurpose::Chat.as_u8(),
            CredentialPurpose::Embedding.as_u8()
        );
        assert_ne!(
            CredentialPurpose::Chat.as_str(),
            CredentialPurpose::Embedding.as_str(),
            "two purposes sharing a binding string would let either open the other's row"
        );
    }

    #[test]
    fn an_unserved_purpose_discriminant_is_refused_rather_than_guessed() {
        assert_eq!(CredentialPurpose::from_u8(2), None);
        assert_eq!(CredentialPurpose::from_u8(u8::MAX), None);
    }
}

#[cfg(test)]
mod provider_kind_tests {
    use super::*;

    #[test]
    fn every_dialect_round_trips_through_its_wire_name() {
        for k in [ProviderKind::OpenAi, ProviderKind::Anthropic] {
            assert_eq!(ProviderKind::from_wire_name(k.as_str()), Some(k));
        }
    }

    #[test]
    fn an_unknown_dialect_is_refused_rather_than_guessed() {
        for name in ["", "OpenAI", "azure", "openai/v1", "gemini"] {
            assert_eq!(
                ProviderKind::from_wire_name(name),
                None,
                "`{name}` names no dialect this build frames a request in"
            );
        }
    }

    #[test]
    fn the_dialects_share_neither_a_wire_name_nor_a_discriminant() {
        assert_ne!(
            ProviderKind::OpenAi.as_str(),
            ProviderKind::Anthropic.as_str()
        );
        assert_ne!(
            ProviderKind::OpenAi as u8,
            ProviderKind::Anthropic as u8,
            "the discriminant is the archived form; two dialects sharing one would \
             read a stored row as the wrong wire shape"
        );
    }

    #[test]
    fn credential_table_refuses_a_foreign_value_type() {
        use redb::ReadableDatabase;

        const FOREIGN_CREDENTIALS: TableDefinition<(&str, [u8; 16], u8), u64> =
            TableDefinition::new("provider_credentials");

        let dir = tempfile::tempdir().unwrap();
        let db = redb::Database::create(dir.path().join("credentials.redb")).unwrap();
        let txn = db.begin_write().unwrap();
        txn.open_table(FOREIGN_CREDENTIALS).unwrap();
        txn.commit().unwrap();

        assert!(matches!(
            db.begin_read().unwrap().open_table(LLM_CREDENTIALS_TABLE),
            Err(redb::TableError::TableTypeMismatch(_))
        ));
    }
}
