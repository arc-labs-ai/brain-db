use super::*;
use crate::admin::subject_eraser::tests::{Fixture, NAMESPACE};
use serde_json::{json, Value};

struct HoldBeforeSecondErasure<'a> {
    driver: &'a dyn SubjectEraser,
    first: [u8; 16],
    held: [u8; 16],
}

impl SubjectEraser for HoldBeforeSecondErasure<'_> {
    fn active_spaces(&self, _: &str) -> Result<Vec<[u8; 16]>, EraseError> {
        Ok(vec![self.first, self.held])
    }

    fn spaces_holding(
        &self,
        namespace: &str,
        subject: SubjectId,
        space: Option<[u8; 16]>,
    ) -> Result<Vec<[u8; 16]>, EraseError> {
        self.driver.spaces_holding(namespace, subject, space)
    }

    fn holds_covering(
        &self,
        namespace: &str,
        space: [u8; 16],
        subject: SubjectId,
    ) -> Result<Vec<LegalHold>, EraseError> {
        self.driver.holds_covering(namespace, space, subject)
    }

    fn erase_in_space<'a>(
        &'a self,
        namespace: &'a str,
        space: [u8; 16],
        subject: SubjectId,
    ) -> Pin<Box<dyn Future<Output = Result<SpaceSubjectEraseOutcome, EraseError>> + Send + 'a>>
    {
        Box::pin(async move {
            if space == self.held {
                assert!(self.driver.hold_set(
                    namespace,
                    space,
                    HoldScope::Subject(subject),
                    "operator",
                    "hold filed during erasure",
                    now_unix_ms(),
                )?);
            }
            self.driver.erase_in_space(namespace, space, subject).await
        })
    }

    fn emit_receipt(
        &self,
        namespace: &str,
        draft: ReceiptDraft,
    ) -> Result<SignedReceipt, EraseError> {
        self.driver.emit_receipt(namespace, draft)
    }

    fn hold_set(
        &self,
        _: &str,
        _: [u8; 16],
        _: HoldScope,
        _: &str,
        _: &str,
        _: u64,
    ) -> Result<bool, EraseError> {
        unreachable!("the erasure handler never places a hold")
    }

    fn hold_release(&self, _: &str, _: [u8; 16], _: HoldScope) -> Result<bool, EraseError> {
        unreachable!("the erasure handler never releases a hold")
    }

    fn holds_in_space(&self, _: &str, _: [u8; 16]) -> Result<Vec<LegalHold>, EraseError> {
        unreachable!("the erasure handler asks only for covering holds")
    }
}

#[tokio::test]
async fn a_hold_filed_after_preflight_excludes_that_space_from_the_receipt() {
    let fixture = Fixture::spawn();
    let first = fixture.create("first").await;
    let held = fixture.create("held").await;
    let name = "late-hold@example.test";
    let first_id = SubjectId::derive_from_string(NAMESPACE, first.into(), name).unwrap();
    let held_id = SubjectId::derive_from_string(NAMESPACE, held.into(), name).unwrap();
    fixture.seed("first", first_id).await;
    fixture.seed("held", held_id).await;

    let driver = HoldBeforeSecondErasure {
        driver: fixture.eraser(),
        first,
        held,
    };
    let payload = Bytes::from(
        json!({
            "namespace": NAMESPACE,
            "subject": { "name": name },
            "phase2_deadline_hours": 24,
        })
        .to_string(),
    );
    let response = erase_body(payload, &driver, "/v1/erasure", "test-request").await;
    assert_eq!(response.status(), StatusCode::MULTI_STATUS);
    let payload = read_to_bytes(response.into_body(), MAX_BODY_BYTES)
        .await
        .unwrap();
    assert!(!payload
        .windows(name.len())
        .any(|window| window == name.as_bytes()));
    let reply: Value = serde_json::from_slice(&payload).unwrap();
    assert_eq!(
        reply["subjects"],
        json!([{ "space": hex32(&first), "subject_id": hex32(&first_id.to_bytes()) }])
    );
    assert_eq!(reply["spaces"], json!([hex32(&first)]));
    assert_eq!(reply["holds_arrived_mid_run"].as_array().unwrap().len(), 1);
    assert_eq!(reply["holds_arrived_mid_run"][0]["space_hex"], hex32(&held));
    assert_eq!(
        reply["holds_arrived_mid_run"][0]["covers"],
        format!("subject {}", hex32(&held_id.to_bytes()))
    );
    assert!(reply.get("errors").is_none());
    assert_eq!(
        fixture.first_receipt().receipt.subjects,
        [ReceiptSubject::new(first, first_id.to_bytes())]
    );

    assert!(fixture
        .eraser()
        .hold_release(NAMESPACE, held, HoldScope::Subject(held_id))
        .unwrap());
    assert!(fixture.erase(held, held_id).await.key_was_live());
    fixture.join().await;
}
