use std::time::Duration;

use brain_core::SpaceId;
use brain_storage::NamespaceUuid;
use uuid::Uuid;

use super::*;

fn identity() -> SpaceIdentity {
    SpaceIdentity::new(
        NamespaceUuid::allocate(),
        SpaceId(Uuid::from_u128(1)),
        Uuid::from_u128(2),
    )
    .expect("valid test identity")
}

#[test]
fn scope_has_no_default_and_round_trips_identity() {
    trait AmbiguousIfDefault<Marker> {
        fn check() {}
    }
    impl<T> AmbiguousIfDefault<()> for T {}
    impl<T: Default> AmbiguousIfDefault<bool> for T {}
    <QueryScope as AmbiguousIfDefault<_>>::check();

    let identity = identity();
    assert_eq!(QueryScope::from_authorized(identity).identity(), identity);
}

#[test]
fn bound_query_rejects_zero_limit() {
    let result = BoundQuery::new(
        QueryScope::from_authorized(identity()),
        None,
        None,
        RowPredicateSummary::Unfiltered,
        0,
        Instant::now() + Duration::from_secs(60),
    );

    assert_eq!(result, Err(QueryScopeError::ZeroLimit));
}

#[test]
fn bound_query_rejects_past_deadline() {
    let result = BoundQuery::new(
        QueryScope::from_authorized(identity()),
        None,
        None,
        RowPredicateSummary::Unfiltered,
        1,
        Instant::now() - Duration::from_secs(1),
    );

    assert_eq!(result, Err(QueryScopeError::PastDeadline));
}

#[test]
fn bound_query_debug_omits_cue_text() {
    let cue = "private cue for this query";
    let scope = QueryScope::from_authorized(identity());
    let deadline = Instant::now() + Duration::from_secs(60);
    let query = BoundQuery::new(
        scope,
        Some(cue),
        Some(384),
        RowPredicateSummary::Filtered,
        7,
        deadline,
    )
    .expect("valid bound query");

    assert_eq!(query.scope(), scope);
    assert!(query.has_cue());
    assert_eq!(query.vector_dimension(), Some(384));
    assert_eq!(query.row_predicate(), RowPredicateSummary::Filtered);
    assert_eq!(query.limit().get(), 7);
    assert_eq!(query.deadline(), deadline);

    assert!(!format!("{query:?}").contains(cue));
    assert!(!format!("{query:#?}").contains(cue));
}
