//! The `RESOLVE` capability and the tier half of the gate on the four
//! operations that move a claim's currency: `resolve_conflict`, `retract`,
//! retroactive invalidation and `re-tier`.
//!
//! Both halves must hold. The bit says the identity may run the operation;
//! the tier says which contests it may run it against, and it is taken
//! against the highest tier present in the contest.

use brain_core::truth::TrustTier;
use brain_metadata::api_keys::bits;
use proptest::prelude::*;

const TIERS: [TrustTier; 4] = [
    TrustTier::Reported,
    TrustTier::Observed,
    TrustTier::Asserted,
    TrustTier::Curated,
];

fn every_bitfield() -> impl Iterator<Item = u32> {
    0..=bits::ALL
}

/// Without the capability bit, no tier is enough.
#[test]
fn the_capability_bit_is_required_at_every_tier() {
    for field in every_bitfield().filter(|f| f & bits::RESOLVE == 0) {
        for actor in TIERS {
            for highest in TIERS {
                assert!(
                    !bits::may_move_currency(field, actor, highest),
                    "{field:#b} moved a claim's currency without RESOLVE"
                );
            }
        }
    }
}

/// With the capability bit, the gate is exactly the tier comparison against
/// the highest tier present in the contest.
#[test]
fn the_gate_is_the_tier_comparison_and_nothing_else() {
    for field in every_bitfield().filter(|f| f & bits::RESOLVE == bits::RESOLVE) {
        for actor in TIERS {
            for highest in TIERS {
                assert_eq!(
                    bits::may_move_currency(field, actor, highest),
                    actor >= highest,
                    "{field:#b}: actor={actor:?} highest={highest:?}"
                );
            }
        }
    }
}

/// The maximum binds whenever the tiers in a contest differ: an identity at
/// the lower of the two is refused, whichever side of the contest is the one
/// it argues for.
#[test]
fn an_identity_below_the_contest_maximum_is_refused() {
    for a in TIERS {
        for b in TIERS {
            if a == b {
                continue;
            }
            let highest = a.max(b);
            let lowest = a.min(b);
            assert!(
                !bits::may_move_currency(bits::RESOLVE, lowest, highest),
                "a {lowest:?} identity resolved a contest reaching {highest:?}"
            );
            assert!(bits::may_move_currency(bits::RESOLVE, highest, highest));
        }
    }
}

/// Defeating a curated claim requires curated, and the full bundle does not
/// substitute for it.
#[test]
fn defeating_a_curated_claim_requires_curated() {
    for actor in [
        TrustTier::Reported,
        TrustTier::Observed,
        TrustTier::Asserted,
    ] {
        assert!(!bits::may_move_currency(
            bits::FULL | bits::RESOLVE,
            actor,
            TrustTier::Curated
        ));
    }
    assert!(bits::may_move_currency(
        bits::RESOLVE,
        TrustTier::Curated,
        TrustTier::Curated
    ));
}

/// A delegated identity writes at `Observed`, so delegating `RESOLVE` cannot
/// reach a contest that an asserted or curated claim is part of.
#[test]
fn a_delegated_resolver_cannot_reach_a_higher_tier_contest() {
    let delegated = bits::delegated_permissions(
        bits::FULL | bits::ACT_AS | bits::RESOLVE,
        bits::STANDARD_SPACE | bits::RESOLVE,
    );
    assert_eq!(delegated & bits::RESOLVE, bits::RESOLVE);
    for highest in [TrustTier::Asserted, TrustTier::Curated] {
        assert!(!bits::may_move_currency(
            delegated,
            TrustTier::Observed,
            highest
        ));
    }
    for highest in [TrustTier::Reported, TrustTier::Observed] {
        assert!(bits::may_move_currency(
            delegated,
            TrustTier::Observed,
            highest
        ));
    }
}

proptest! {
    /// Undefined bits never stand in for the capability.
    #[test]
    fn an_undefined_bit_never_substitutes_for_the_capability(
        field in any::<u32>(),
        actor in 0usize..4,
        highest in 0usize..4,
    ) {
        let decided = bits::may_move_currency(field, TIERS[actor], TIERS[highest]);
        prop_assert_eq!(
            decided,
            field & bits::RESOLVE == bits::RESOLVE && TIERS[actor] >= TIERS[highest]
        );
    }

    /// The gate never depends on which claim survives: the same contest
    /// maximum decides, however the pair is ordered.
    #[test]
    fn the_gate_is_symmetric_in_the_contested_pair(
        a in 0usize..4,
        b in 0usize..4,
        actor in 0usize..4,
    ) {
        let forward = bits::may_move_currency(bits::RESOLVE, TIERS[actor], TIERS[a].max(TIERS[b]));
        let backward = bits::may_move_currency(bits::RESOLVE, TIERS[actor], TIERS[b].max(TIERS[a]));
        prop_assert_eq!(forward, backward);
    }
}
