use super::*;

fn dimensions(value: u64) -> [OperatorBudget; 4] {
    [
        OperatorBudget::new(value, 0, 0, 0),
        OperatorBudget::new(0, value, 0, 0),
        OperatorBudget::new(0, 0, value, 0),
        OperatorBudget::new(0, 0, 0, value),
    ]
}

#[test]
fn aggregate_budget_rejects_sum_over_ceiling() {
    let ceiling = OperatorBudget::new(10, 10, 10, 10);
    let budget = QueryBudget::new(ceiling);
    assert_eq!(budget.admit(&[]), Ok(()));
    assert_eq!(budget.admit(&dimensions(10)), Ok(()));

    for operator in dimensions(6) {
        assert_eq!(budget.admit(&[operator]), Ok(()));
        assert_eq!(
            budget.admit(&[operator, operator]),
            Err(QueryBudgetError::CeilingExceeded)
        );
    }

    let elapsed = Duration::from_millis(1);
    let metrics = OperatorMetrics::new(ceiling, ceiling, elapsed).expect("counts at ceiling");
    assert_eq!(metrics.counts(), ceiling);
    assert_eq!(metrics.elapsed(), elapsed);
    for counts in dimensions(11) {
        assert_eq!(
            OperatorMetrics::new(ceiling, counts, elapsed),
            Err(QueryBudgetError::CeilingExceeded)
        );
    }
}

#[test]
fn aggregate_budget_overflow_is_refusal() {
    let budget = QueryBudget::new(OperatorBudget::new(u64::MAX, u64::MAX, u64::MAX, u64::MAX));
    for (max, one) in dimensions(u64::MAX).into_iter().zip(dimensions(1)) {
        assert_eq!(budget.admit(&[max]), Ok(()));
        assert_eq!(budget.admit(&[max, one]), Err(QueryBudgetError::Overflow));
    }
}

#[test]
fn estimate_unknown_is_not_zero() {
    assert_ne!(Estimate::Unknown, Estimate::Exact(0));
    assert_ne!(Estimate::Unknown, Estimate::Estimated(0));
    assert_ne!(Estimate::Exact(0), Estimate::Estimated(0));
}
