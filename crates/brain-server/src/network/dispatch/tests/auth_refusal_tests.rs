//! A refused AUTH closes the connection with the code its cause names:
//! a missing, unknown or revoked key is Unauthenticated, an unsupported
//! method is NoSuchAuthMethod, and an unreadable key store is
//! AuthBackendUnavailable. No refusal establishes the connection.

use super::*;

struct RefusingKeyActivity {
    refusal: fn() -> AuthError,
}

impl KeyActivity for RefusingKeyActivity {
    fn resolve_handshake(self: Arc<Self>, _auth: &AuthPayload) -> Result<RequestScope, AuthError> {
        Err((self.refusal)())
    }

    fn is_key_active(&self, _key_hash: &[u8; 32]) -> Result<bool, brain_metadata::ApiKeyError> {
        unreachable!("a refused AUTH never establishes a key")
    }
}

#[tokio::test]
async fn each_auth_refusal_closes_with_the_code_its_cause_names() {
    let cases: [(fn() -> AuthError, ErrorCode); 5] = [
        (|| AuthError::Missing, ErrorCode::Unauthenticated),
        (|| AuthError::Unknown, ErrorCode::Unauthenticated),
        (|| AuthError::Revoked, ErrorCode::Unauthenticated),
        (|| AuthError::UnsupportedMethod, ErrorCode::NoSuchAuthMethod),
        (
            || {
                AuthError::Storage(brain_metadata::ApiKeyError::Table(
                    redb::TableError::TableDoesNotExist("api_keys".into()),
                ))
            },
            ErrorCode::AuthBackendUnavailable,
        ),
    ];
    let topo = test_topology();
    for (refusal, expected) in cases {
        let mut state = ConnState::new(true);
        assert!(matches!(
            dispatch_frame(build_hello_frame(), &mut state, &topo),
            Action::Inline(_)
        ));
        let Action::Authenticate(auth) = dispatch_frame(auth_frame(vec![1]), &mut state, &topo)
        else {
            panic!("expected pending AUTH");
        };
        let action = auth
            .complete_with_store(&mut state, &topo, Arc::new(RefusingKeyActivity { refusal }))
            .await;
        let Action::CloseWith(reply) = action else {
            panic!("{:?}: a refused AUTH closes the connection", refusal());
        };
        assert_eq!(
            error_code_of(&reply),
            ErrorCodeWire::from(expected) as u16,
            "{:?}",
            refusal()
        );
        assert!(!matches!(state.phase, ConnPhase::Established { .. }));
    }
}
