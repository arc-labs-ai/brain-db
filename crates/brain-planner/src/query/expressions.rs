use std::cmp::Ordering;

/// A variable slot assigned by the binder.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct Var(pub u32);

/// A relation occurrence in a plan, independent of the stored relation identity.
#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct RelationOccurrence(pub u32);

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum TimeAxis {
    /// The recorded image selected by the snapshot.
    Record,
    /// The source's assertion time.
    Asserted,
    Valid,
    Event,
    SaidAt,
}

impl TimeAxis {
    /// Signed said-at nanoseconds in chronological unsigned key order.
    pub const fn said_at_key(instant: i64) -> u64 {
        (instant as u64) ^ (1 << (i64::BITS - 1))
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum IdentityType {
    Entity,
    Relation,
    Claim,
    Memory,
    Occurrence,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum ScalarType {
    Bool,
    Integer,
    Unsigned,
    Float,
    Text,
    Bytes,
    Identity(IdentityType),
    Time(TimeAxis),
    Interval(TimeAxis),
}

impl ScalarType {
    pub fn is_orderable(self) -> bool {
        !matches!(self, Self::Interval(_))
    }
}

/// Finite numbers use numeric equality, with one representation of zero.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct FiniteFloat(u64);

impl FiniteFloat {
    pub fn new(value: f64) -> Result<Self, BindingError> {
        if !value.is_finite() {
            return Err(BindingError::NonFinite);
        }
        Ok(Self(if value == 0.0 { 0 } else { value.to_bits() }))
    }

    pub fn get(self) -> f64 {
        f64::from_bits(self.0)
    }
}

/// A half-open interval on a named time axis. Either endpoint can be unbounded.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct TimeRange {
    axis: TimeAxis,
    start: Option<u64>,
    end: Option<u64>,
}

impl TimeRange {
    pub fn new(axis: TimeAxis, start: Option<u64>, end: Option<u64>) -> Result<Self, BindingError> {
        if start.zip(end).is_some_and(|(start, end)| start >= end) {
            return Err(BindingError::InvalidRange);
        }
        Ok(Self { axis, start, end })
    }

    /// A retained validity window can have been closed at its own start.
    pub fn empty(axis: TimeAxis) -> Self {
        Self {
            axis,
            start: Some(0),
            end: Some(0),
        }
    }

    pub fn said_at(start: Option<i64>, end: Option<i64>) -> Result<Self, BindingError> {
        Self::new(
            TimeAxis::SaidAt,
            start.map(TimeAxis::said_at_key),
            end.map(TimeAxis::said_at_key),
        )
    }

    pub fn axis(self) -> TimeAxis {
        self.axis
    }

    pub fn bounds(self) -> (Option<u64>, Option<u64>) {
        (self.start, self.end)
    }

    fn contains(self, point: u64) -> bool {
        self.start.is_none_or(|start| start <= point) && self.end.is_none_or(|end| point < end)
    }

    fn overlaps(self, other: Self) -> bool {
        !self.is_empty()
            && !other.is_empty()
            && self
                .start
                .zip(other.end)
                .is_none_or(|(start, end)| start < end)
            && other
                .start
                .zip(self.end)
                .is_none_or(|(start, end)| start < end)
    }

    fn is_empty(self) -> bool {
        self.start.is_some() && self.start == self.end
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum TimeForm {
    Point,
    Interval,
}

impl TimeForm {
    fn scalar_type(self, axis: TimeAxis) -> ScalarType {
        match self {
            Self::Point => ScalarType::Time(axis),
            Self::Interval => ScalarType::Interval(axis),
        }
    }
}

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub enum Scalar {
    Null(ScalarType),
    Bool(bool),
    Integer(i64),
    Unsigned(u64),
    Float(FiniteFloat),
    Text(Box<str>),
    Bytes(Box<[u8]>),
    Identity(IdentityType, [u8; 16]),
    Time(TimeAxis, u64),
    Interval(TimeRange),
    /// The source cannot establish whether this occurrence has a time value.
    MissingTime(TimeAxis, TimeForm),
}

impl Scalar {
    pub fn said_at(instant: i64) -> Self {
        Self::Time(TimeAxis::SaidAt, TimeAxis::said_at_key(instant))
    }

    pub fn scalar_type(&self) -> ScalarType {
        match self {
            Self::Null(kind) => *kind,
            Self::Bool(_) => ScalarType::Bool,
            Self::Integer(_) => ScalarType::Integer,
            Self::Unsigned(_) => ScalarType::Unsigned,
            Self::Float(_) => ScalarType::Float,
            Self::Text(_) => ScalarType::Text,
            Self::Bytes(_) => ScalarType::Bytes,
            Self::Identity(kind, _) => ScalarType::Identity(*kind),
            Self::Time(axis, _) => ScalarType::Time(*axis),
            Self::Interval(range) => ScalarType::Interval(range.axis()),
            Self::MissingTime(axis, form) => form.scalar_type(*axis),
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Self::Null(_))
    }

    pub fn require_derived(&self) -> Result<(), BindingError> {
        if let Self::MissingTime(axis, _) = self {
            return Err(BindingError::MissingTimeDerivation(*axis));
        }
        Ok(())
    }

    /// Compare non-null values of the same orderable type.
    pub fn compare(&self, other: &Self) -> Result<Option<Ordering>, BindingError> {
        self.require_derived()?;
        other.require_derived()?;
        let kind = self.scalar_type();
        kind.require(other.scalar_type())?;
        kind.require_orderable()?;
        Ok(match (self, other) {
            (Self::Bool(left), Self::Bool(right)) => Some(left.cmp(right)),
            (Self::Integer(left), Self::Integer(right)) => Some(left.cmp(right)),
            (Self::Unsigned(left), Self::Unsigned(right)) => Some(left.cmp(right)),
            (Self::Float(left), Self::Float(right)) => Some(left.get().total_cmp(&right.get())),
            (Self::Text(left), Self::Text(right)) => Some(left.cmp(right)),
            (Self::Bytes(left), Self::Bytes(right)) => Some(left.cmp(right)),
            (Self::Identity(_, left), Self::Identity(_, right)) => Some(left.cmp(right)),
            (Self::Time(_, left), Self::Time(_, right)) => Some(left.cmp(right)),
            _ => None,
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Field {
    var: Var,
    kind: ScalarType,
    nullable: bool,
    occurrence: Option<RelationOccurrence>,
}

impl Field {
    pub fn required(var: Var, kind: ScalarType) -> Self {
        Self {
            var,
            kind,
            nullable: false,
            occurrence: None,
        }
    }

    pub fn optional(var: Var, kind: ScalarType) -> Self {
        Self {
            var,
            kind,
            nullable: true,
            occurrence: None,
        }
    }

    pub fn time(var: Var, occurrence: RelationOccurrence, axis: TimeAxis, form: TimeForm) -> Self {
        Self {
            occurrence: Some(occurrence),
            ..Self::optional(var, form.scalar_type(axis))
        }
    }

    pub fn occurrence(self) -> Option<RelationOccurrence> {
        self.occurrence
    }

    pub fn var(self) -> Var {
        self.var
    }

    pub fn scalar_type(self) -> ScalarType {
        self.kind
    }

    pub fn nullable(self) -> bool {
        self.nullable
    }

    pub fn check(self, value: &Scalar) -> Result<(), BindingError> {
        self.kind.require(value.scalar_type())?;
        if !self.nullable && value.is_null() {
            return Err(BindingError::NullBinding(self.var));
        }
        Ok(())
    }
}

/// Fields are unique and stored in variable-slot order.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RowShape(Box<[Field]>);

impl RowShape {
    pub fn new(mut fields: Vec<Field>) -> Result<Self, BindingError> {
        fields.sort_unstable_by_key(|field| field.var);
        if let Some(pair) = fields.windows(2).find(|pair| pair[0].var == pair[1].var) {
            return Err(BindingError::DuplicateBinding(pair[0].var));
        }
        Ok(Self(fields.into_boxed_slice()))
    }

    pub fn fields(&self) -> &[Field] {
        &self.0
    }

    pub fn position(&self, var: Var) -> Result<usize, BindingError> {
        self.0
            .binary_search_by_key(&var, |field| field.var)
            .map_err(|_| BindingError::Unbound(var))
    }

    pub fn field(&self, var: Var) -> Result<Field, BindingError> {
        self.position(var).map(|slot| self.0[slot])
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Operand {
    Field(Var),
    Literal(Scalar),
}

impl Operand {
    fn scalar_type(&self, shape: &RowShape) -> Result<ScalarType, BindingError> {
        match self {
            Self::Field(var) => Ok(shape.field(*var)?.scalar_type()),
            Self::Literal(value) => Ok(value.scalar_type()),
        }
    }

    fn value<'a>(
        &'a self,
        lookup: impl Fn(Var) -> Option<&'a Scalar>,
    ) -> Result<&'a Scalar, BindingError> {
        let value = match self {
            Self::Field(var) => lookup(*var).ok_or(BindingError::Unbound(*var))?,
            Self::Literal(value) => value,
        };
        value.require_derived()?;
        Ok(value)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Comparison {
    Equal,
    NotEqual,
    Less,
    LessOrEqual,
    Greater,
    GreaterOrEqual,
}

impl Comparison {
    fn check(self, left: ScalarType, right: ScalarType) -> Result<(), BindingError> {
        left.require(right)?;
        if !matches!(self, Self::Equal | Self::NotEqual) {
            left.require_orderable()?;
        }
        Ok(())
    }

    fn evaluate(self, left: &Scalar, right: &Scalar) -> Result<Truth, BindingError> {
        self.check(left.scalar_type(), right.scalar_type())?;
        if left.is_null() || right.is_null() {
            return Ok(Truth::Unknown);
        }
        let result = match self {
            Self::Equal => left == right,
            Self::NotEqual => left != right,
            ordering => {
                let compared = left.compare(right)?;
                match ordering {
                    Self::Less => compared == Some(Ordering::Less),
                    Self::LessOrEqual => compared.is_some_and(Ordering::is_le),
                    Self::Greater => compared == Some(Ordering::Greater),
                    Self::GreaterOrEqual => compared.is_some_and(Ordering::is_ge),
                    Self::Equal | Self::NotEqual => unreachable!("equality is handled directly"),
                }
            }
        };
        Ok(Truth::from(result))
    }
}

/// Positive assertions accept only True.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Truth {
    False,
    Unknown,
    True,
}

impl From<bool> for Truth {
    fn from(value: bool) -> Self {
        if value {
            Self::True
        } else {
            Self::False
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum UnknownTime {
    #[default]
    Exclude,
    Include,
}

/// A hard time constraint over a named axis of one relation occurrence.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OccurrenceTimePredicate {
    occurrence: RelationOccurrence,
    range: TimeRange,
    form: TimeForm,
    unknown: UnknownTime,
}

impl OccurrenceTimePredicate {
    pub fn new(
        occurrence: RelationOccurrence,
        range: TimeRange,
        form: TimeForm,
    ) -> Result<Self, BindingError> {
        if range.axis() == TimeAxis::Record {
            return Err(BindingError::RecordTimePredicate);
        }
        Ok(Self {
            occurrence,
            range,
            form,
            unknown: UnknownTime::default(),
        })
    }

    pub fn with_unknown(mut self, unknown: UnknownTime) -> Self {
        self.unknown = unknown;
        self
    }

    pub fn occurrence(self) -> RelationOccurrence {
        self.occurrence
    }

    pub fn axis(self) -> TimeAxis {
        self.range.axis()
    }

    pub fn form(self) -> TimeForm {
        self.form
    }

    pub fn range(self) -> TimeRange {
        self.range
    }

    pub fn unknown_policy(self) -> UnknownTime {
        self.unknown
    }

    fn check(self, field: Field) -> Result<(), BindingError> {
        self.form
            .scalar_type(self.axis())
            .require(field.scalar_type())?;
        if field.occurrence() != Some(self.occurrence) {
            return Err(BindingError::TimeFieldOccurrence {
                field: field.var(),
                occurrence: self.occurrence,
            });
        }
        Ok(())
    }

    fn evaluate(self, value: &Scalar) -> Result<Truth, BindingError> {
        self.form
            .scalar_type(self.axis())
            .require(value.scalar_type())?;
        value.require_derived()?;
        Ok(match value {
            Scalar::Time(_, point) => Truth::from(self.range.contains(*point)),
            Scalar::Interval(other) => Truth::from(self.range.overlaps(*other)),
            Scalar::Null(_) if self.unknown == UnknownTime::Include => Truth::True,
            _ => Truth::Unknown,
        })
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Expr {
    Test(Operand),
    Compare(Comparison, Operand, Operand),
    IsNull(Operand),
    Contains(TimeRange, Operand),
    Overlaps(TimeRange, Operand),
    OccurrenceTime(OccurrenceTimePredicate, Var),
    Not(Box<Self>),
    And(Box<[Self]>),
    Or(Box<[Self]>),
}

impl Expr {
    pub fn check(&self, shape: &RowShape) -> Result<(), BindingError> {
        match self {
            Self::Test(value) => ScalarType::Bool.require(value.scalar_type(shape)?),
            Self::Compare(op, left, right) => {
                op.check(left.scalar_type(shape)?, right.scalar_type(shape)?)
            }
            Self::IsNull(value) => value.scalar_type(shape).map(|_| ()),
            Self::Contains(range, value) => {
                ScalarType::Time(range.axis()).require(value.scalar_type(shape)?)
            }
            Self::Overlaps(range, value) => {
                ScalarType::Interval(range.axis()).require(value.scalar_type(shape)?)
            }
            Self::OccurrenceTime(predicate, field) => predicate.check(shape.field(*field)?),
            Self::Not(expr) => expr.check(shape),
            Self::And(exprs) | Self::Or(exprs) => {
                exprs.iter().try_for_each(|expr| expr.check(shape))
            }
        }
    }

    pub fn evaluate<'a>(
        &'a self,
        lookup: impl Fn(Var) -> Option<&'a Scalar>,
    ) -> Result<Truth, BindingError> {
        self.evaluate_metered(lookup, || Ok(()))
    }

    pub fn evaluate_metered<'a, E: From<BindingError>>(
        &'a self,
        lookup: impl Fn(Var) -> Option<&'a Scalar>,
        mut charge: impl FnMut() -> Result<(), E>,
    ) -> Result<Truth, E> {
        self.eval(&lookup, &mut charge)
    }

    fn eval<'a, E: From<BindingError>>(
        &'a self,
        lookup: &impl Fn(Var) -> Option<&'a Scalar>,
        charge: &mut impl FnMut() -> Result<(), E>,
    ) -> Result<Truth, E> {
        use Truth::{False, True, Unknown};

        charge()?;
        match self {
            Self::Test(operand) => {
                let value = operand.value(lookup)?;
                ScalarType::Bool.require(value.scalar_type())?;
                Ok(match value {
                    Scalar::Bool(value) => Truth::from(*value),
                    _ => Unknown,
                })
            }
            Self::Compare(op, left, right) => {
                Ok(op.evaluate(left.value(lookup)?, right.value(lookup)?)?)
            }
            Self::IsNull(operand) => Ok(Truth::from(operand.value(lookup)?.is_null())),
            Self::Contains(range, operand) => {
                let value = operand.value(lookup)?;
                ScalarType::Time(range.axis()).require(value.scalar_type())?;
                Ok(match value {
                    Scalar::Time(_, point) => Truth::from(range.contains(*point)),
                    _ => Unknown,
                })
            }
            Self::Overlaps(range, operand) => {
                let value = operand.value(lookup)?;
                ScalarType::Interval(range.axis()).require(value.scalar_type())?;
                Ok(match value {
                    Scalar::Interval(other) => Truth::from(range.overlaps(*other)),
                    _ => Unknown,
                })
            }
            Self::OccurrenceTime(predicate, field) => {
                let value = lookup(*field).ok_or(BindingError::Unbound(*field))?;
                Ok(predicate.evaluate(value)?)
            }
            Self::Not(expr) => Ok(match expr.eval(lookup, charge)? {
                False => True,
                True => False,
                Unknown => Unknown,
            }),
            Self::And(exprs) => Self::fold(exprs, lookup, charge, False, True),
            Self::Or(exprs) => Self::fold(exprs, lookup, charge, True, False),
        }
    }

    fn fold<'a, E: From<BindingError>>(
        exprs: &'a [Self],
        lookup: &impl Fn(Var) -> Option<&'a Scalar>,
        charge: &mut impl FnMut() -> Result<(), E>,
        decisive: Truth,
        mut result: Truth,
    ) -> Result<Truth, E> {
        for expr in exprs {
            let value = expr.eval(lookup, charge)?;
            if value == decisive {
                return Ok(decisive);
            }
            if value == Truth::Unknown {
                result = value;
            }
        }
        Ok(result)
    }
}

impl ScalarType {
    pub fn require(self, actual: Self) -> Result<(), BindingError> {
        if self != actual {
            return Err(BindingError::TypeMismatch {
                expected: self,
                actual,
            });
        }
        Ok(())
    }

    pub fn require_orderable(self) -> Result<(), BindingError> {
        if !self.is_orderable() {
            return Err(BindingError::Unorderable(self));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum BindingError {
    #[error("variable {0:?} is unbound")]
    Unbound(Var),
    #[error("variable {0:?} has more than one binding")]
    DuplicateBinding(Var),
    #[error("variable {0:?} requires a non-null value")]
    NullBinding(Var),
    #[error("expected {expected:?}, found {actual:?}")]
    TypeMismatch {
        expected: ScalarType,
        actual: ScalarType,
    },
    #[error("{0:?} is not orderable")]
    Unorderable(ScalarType),
    #[error("interval start must precede its end")]
    InvalidRange,
    #[error("floating-point bindings must be finite")]
    NonFinite,
    #[error("record time selects a snapshot")]
    RecordTimePredicate,
    #[error("time field {field:?} does not belong to {occurrence:?}")]
    TimeFieldOccurrence {
        field: Var,
        occurrence: RelationOccurrence,
    },
    #[error("derivation coverage is missing for the {0:?} time axis")]
    MissingTimeDerivation(TimeAxis),
}
