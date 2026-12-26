//! A statement read with an inclusive object-time range `[lo, hi]` matches a
//! non-event claim exactly when the claim is in force at some instant of the
//! range over its half-open window `[valid_from, valid_to)`: a claim that ends
//! where the range starts does not match, and a claim displaced before it
//! began (its end is its start) matches no range.

use brain_core::{
    EntityId, EvidenceRef, ExtractorId, Polarity, PredicateId, Statement, StatementId,
    StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_ops::resolution::time_admits;

const T0: u64 = 1_700_000_000_000_000_000;

fn fact(valid_from: Option<u64>, valid_to: Option<u64>) -> Statement {
    let mut statement = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(EntityId::new()),
        PredicateId::default(),
        StatementObject::Value(StatementValue::Text("open".into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::default(),
        ExtractorId::from(0),
        T0,
        1,
    );
    statement.valid_from_unix_nanos = valid_from;
    statement.valid_to_unix_nanos = valid_to;
    statement
}

#[test]
fn a_claim_displaced_before_it_began_matches_no_time_range() {
    let displaced = fact(Some(T0 + 110), Some(T0 + 110));
    for (lo, hi) in [(T0 + 110, T0 + 110), (T0 + 100, T0 + 120), (T0, u64::MAX)] {
        assert!(!time_admits(&displaced, lo, hi), "[{lo}, {hi}]");
    }
}

#[test]
fn a_claim_matches_a_range_exactly_when_it_is_in_force_inside_it() {
    let lease = fact(Some(T0 + 100), Some(T0 + 200));
    assert!(time_admits(&lease, T0 + 199, T0 + 300));
    assert!(time_admits(&lease, T0, T0 + 100));
    assert!(
        !time_admits(&lease, T0 + 200, T0 + 300),
        "ended where the range starts"
    );
    assert!(
        !time_admits(&lease, T0, T0 + 99),
        "begins after the range ends"
    );
    let unstarted = fact(None, None);
    assert!(
        time_admits(&unstarted, T0, T0),
        "an unset start is the extraction instant"
    );
    assert!(!time_admits(&unstarted, 0, T0 - 1));
    assert!(time_admits(&unstarted, T0, u64::MAX));
}
