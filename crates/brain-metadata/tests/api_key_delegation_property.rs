//! Delegation attenuates — the four properties, over the whole bit set.
//!
//! The capability bitfield is twelve bits, so `0..=bits::ALL` enumerates every
//! bitfield that exists and the first three properties are proved by
//! exhaustion rather than sampled. Chains longer than two hops are sampled,
//! with the adversarial worst case (a re-delegation naming every bit) also
//! proved exhaustively.

use brain_metadata::api_keys::bits;
use proptest::prelude::*;

/// Every bitfield the engine can hold, undefined bits excluded.
fn every_bitfield() -> impl Iterator<Item = u32> {
    0..=bits::ALL
}

/// A delegated grant is never a superset of the delegator's own grant.
#[test]
fn a_delegated_grant_never_exceeds_its_delegator() {
    for delegator in every_bitfield() {
        for grant in every_bitfield() {
            let effective = bits::delegated_permissions(delegator, grant);
            assert_eq!(
                effective & !delegator,
                0,
                "delegator={delegator:#b} grant={grant:#b} yielded {effective:#b}, \
                 which holds a bit the delegator does not"
            );
        }
    }
}

/// No bit that can mint, grant or widen authority survives delegation.
#[test]
fn no_authority_widening_bit_survives_delegation() {
    for delegator in every_bitfield() {
        for grant in every_bitfield() {
            let effective = bits::delegated_permissions(delegator, grant);
            assert_eq!(
                effective & bits::NON_DELEGABLE,
                0,
                "delegator={delegator:#b} grant={grant:#b} yielded {effective:#b}, \
                 which can mint, grant or widen authority"
            );
        }
    }
}

/// Re-delegation cannot regain a bit lost at an earlier hop, and the worst
/// case is a re-delegation that names every bit there is.
#[test]
fn a_maximal_re_delegation_regains_nothing() {
    for delegator in every_bitfield() {
        for grant in every_bitfield() {
            let hop1 = bits::delegated_permissions(delegator, grant);
            let hop2 = bits::delegated_permissions(hop1, bits::ALL);
            assert_eq!(
                hop2 & !hop1,
                0,
                "delegator={delegator:#b} grant={grant:#b}: hop2={hop2:#b} regained a bit \
                 absent from hop1={hop1:#b}"
            );
            assert_eq!(hop2, hop1, "a delegable set is a fixpoint of delegation");
        }
    }
}

/// A delegation that names nothing receives nothing: no floor is ORed in.
#[test]
fn an_unnamed_delegation_receives_nothing() {
    for delegator in every_bitfield() {
        assert_eq!(bits::delegated_permissions(delegator, 0), 0);
        assert_eq!(bits::delegated_permissions(0, delegator), 0);
    }
}

/// The standard space set a delegated identity needs still works: every
/// delegator that holds it can hand it over whole, and the result permits
/// ordinary reads and writes.
#[test]
fn the_standard_space_set_delegates_intact() {
    for delegator in every_bitfield() {
        let effective = bits::delegated_permissions(delegator, bits::STANDARD_SPACE);
        if delegator & bits::STANDARD_SPACE == bits::STANDARD_SPACE {
            assert_eq!(effective, bits::STANDARD_SPACE);
            for op in [bits::ENCODE, bits::RECALL, bits::FORGET, bits::LINK] {
                assert_eq!(effective & op, op, "ordinary space op {op:#b} refused");
            }
        } else {
            assert_eq!(effective, delegator & bits::STANDARD_SPACE);
        }
    }
}

proptest! {
    /// Along a chain of any length, each hop is a subset of the one before
    /// it, so a bit lost at any hop is lost for every hop after it.
    #[test]
    fn a_delegation_chain_decreases_monotonically(
        root in 0u32..=bits::ALL,
        grants in prop::collection::vec(0u32..=bits::ALL, 1..8),
    ) {
        let mut current = root;
        for grant in grants {
            let next = bits::delegated_permissions(current, grant);
            prop_assert_eq!(next & !current, 0, "hop regained a bit: {:#b} -> {:#b}", current, next);
            prop_assert_eq!(next & bits::NON_DELEGABLE, 0);
            current = next;
        }
        prop_assert_eq!(current & !root, 0, "the chain ended above its root");
    }

    /// Undefined bits are never handed out, whatever a request asks for.
    #[test]
    fn an_undefined_bit_is_never_delegated(delegator in any::<u32>(), grant in any::<u32>()) {
        prop_assert_eq!(bits::delegated_permissions(delegator, grant) & !bits::ALL, 0);
    }
}
