use std::collections::HashMap;

use proptest::prelude::*;

use super::*;

#[test]
fn a_facet_count_entry_costs_the_documented_bytes() {
    assert_eq!(exact_entry_bytes::<[u8; 32]>(), 41);
    assert_eq!(exact_entry_bytes::<u64>(), 17);
    assert_eq!(exact_entry_bytes::<u32>(), 17);
    assert_eq!(overflow_entry_bytes::<[u8; 32]>(), 81);
    assert_eq!(overflow_entry_bytes::<u64>(), 33);
    assert_eq!(overflow_entry_bytes::<u32>(), 33);
}

proptest! {
    #[test]
    fn past_its_cap_a_facet_answers_an_upper_bound_and_never_an_undercount(
        updates in prop::collection::vec((0_u64..16, any::<bool>()), 32..512),
        budget in 0_usize..1024,
    ) {
        let mut truth = HashMap::<u64, u64>::new();
        let mut facet = FacetCounts::new(budget);
        for (key, add) in updates {
            let count = truth.entry(key).or_default();
            if add {
                *count += 1;
                facet.add(key);
            } else if *count > 0 {
                *count -= 1;
                facet.remove(key);
            }
            prop_assert!(facet.exact.len() <= facet.exact_cap);
            prop_assert!(facet.overflow.counters.len() <= facet.overflow.capacity);
            for value in 0..17 {
                let real = truth.get(&value).copied().unwrap_or(0);
                let answer = facet.matches(value);
                prop_assert!(answer.upper().unwrap() >= real);
                if facet.exact.contains_key(&value) {
                    prop_assert_eq!(answer, PredicateMatches::exactly(real));
                } else {
                    prop_assert!(!answer.is_exact());
                }
            }
        }
    }
}

#[test]
fn a_missed_add_discards_the_counts_and_a_missed_removal_demotes_them_to_upper_bounds() {
    let budget = 4096;
    let mut facets = FacetSet::new(budget, None);
    let session = MatchFacet::Session(brain_core::SessionId(1));
    let day = MatchFacet::Day(2);
    facets.row_change(None, Some(CurrentFacets::new(1, 2)));
    facets.reconcile(
        FacetTotals {
            current: Some(1),
            speaker_postings: Some(0),
        },
        None,
    );
    for facet in [session, day] {
        assert_eq!(
            facets.predicate_matches(facet),
            PredicateMatches::exactly(1)
        );
    }
    facets.reconcile(
        FacetTotals {
            current: Some(0),
            speaker_postings: Some(0),
        },
        None,
    );
    for facet in [session, day] {
        assert_eq!(
            facets.predicate_matches(facet),
            PredicateMatches::at_most(1)
        );
    }
    facets.reconcile(
        FacetTotals {
            current: Some(2),
            speaker_postings: Some(1),
        },
        None,
    );
    for facet in [session, day] {
        assert_eq!(facets.predicate_matches(facet), PredicateMatches::unknown());
    }
    assert!(facets.wants_build());
    assert!(!facets.installable());
}
