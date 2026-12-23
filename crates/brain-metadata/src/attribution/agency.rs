//! Which recorded entity kinds name agents, and the range `brain:holds`
//! declares over them.
//!
//! Both are schema data, never names in code. A detection label the schema
//! marks `agent` names an agent: an entity recorded under that label's key acts
//! and holds. The system schema marks its own labels, and a space's schema
//! marks the labels it declares ("clinician", "service_account"), so every kind
//! either declares is an agent kind of that space. `brain:holds` declares
//! `agent_holder`: an entity recorded as an agent kind is held only by an
//! entity recorded as an agent kind. An entity with no recorded kind never
//! decides either.

use std::collections::BTreeSet;
use std::sync::{Arc, OnceLock};

use brain_core::EntityKind;
use brain_protocol::schema::{DetectionLabelGroup, Schema, SchemaItem};
use redb::{ReadTransaction, WriteTransaction};

use crate::facet::HoldsPredicate;
use crate::space_schema::{
    read_space_schema, read_space_schema_inside_wtxn, ActiveSpaceSchema, SpaceSchemaError,
};
use crate::system_schema::{system_declarations, SystemDeclarationError};
use crate::RowScope;

/// Why the agent kinds or the holding range of a space could not be read.
#[derive(Debug, thiserror::Error)]
pub enum AgencyReadError {
    #[error("system schema: {0}")]
    System(#[from] SystemDeclarationError),
    #[error("space schema: {0}")]
    Space(#[from] SpaceSchemaError),
}

/// The recorded entity kinds the schema in force marks as agents.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AgentKinds(BTreeSet<Box<str>>);

impl AgentKinds {
    /// The kinds the detection labels of `schema` mark `agent`.
    #[must_use]
    pub fn declared(schema: &Schema) -> Self {
        let mut kinds = Self::default();
        kinds.extend(schema.items.iter().filter_map(|item| match item {
            SchemaItem::DetectionLabelGroup(group) => Some(group),
            _ => None,
        }));
        kinds
    }

    /// The agent kinds of the space `scope`: the system schema's, then the
    /// space's own.
    pub fn of_space(rtxn: &ReadTransaction, scope: RowScope) -> Result<Self, AgencyReadError> {
        Ok(Self::with_space(
            SystemAgency::get()?,
            declared_or_none(read_space_schema(rtxn, scope))?,
        ))
    }

    /// The agent kinds of the space `scope`, read inside a write transaction.
    pub fn of_space_inside_wtxn(
        wtxn: &WriteTransaction,
        scope: RowScope,
    ) -> Result<Self, AgencyReadError> {
        Ok(Self::with_space(
            SystemAgency::get()?,
            read_space_schema_inside_wtxn(wtxn, scope)?,
        ))
    }

    /// Whether an entity recorded as `kind` is an agent.
    #[must_use]
    pub fn names_agent(&self, kind: &str) -> bool {
        EntityKind::of_label(kind).is_some_and(|kind| self.0.contains(kind.as_str()))
    }

    fn with_space(system: Arc<SystemAgency>, space: Option<ActiveSpaceSchema>) -> Self {
        let mut kinds = system.agents.clone();
        if let Some(space) = space {
            kinds.extend(space.decls().label_groups().map(|(_, group)| group));
        }
        kinds
    }

    fn extend<'a>(&mut self, groups: impl IntoIterator<Item = &'a DetectionLabelGroup>) {
        self.0.extend(
            groups
                .into_iter()
                .flat_map(|group| &group.labels)
                .filter(|label| label.agent)
                .filter_map(|label| EntityKind::of_label(&label.key))
                .map(|kind| kind.as_str().into()),
        );
    }
}

/// The space's active schema; `None` when the space declared none, including
/// on a generation whose schema table was never created.
fn declared_or_none(
    read: Result<Option<ActiveSpaceSchema>, SpaceSchemaError>,
) -> Result<Option<ActiveSpaceSchema>, SpaceSchemaError> {
    match read {
        Err(SpaceSchemaError::Table(redb::TableError::TableDoesNotExist(_))) => Ok(None),
        read => read,
    }
}

/// The range `brain:holds` declares over agents, with the agent kinds of the
/// space it is read for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HoldingRange {
    agent_holder: bool,
    agents: AgentKinds,
}

impl HoldingRange {
    /// The range `system` declares for `brain:holds` over the agent kinds
    /// `agents`.
    #[must_use]
    pub fn declared(system: &Schema, agents: AgentKinds) -> Self {
        Self {
            agent_holder: HoldsPredicate::declaration(system)
                .is_some_and(|holds| holds.agent_holder),
            agents,
        }
    }

    /// The holding range in force in the space `scope`, read inside a write
    /// transaction.
    pub fn of_space_inside_wtxn(
        wtxn: &WriteTransaction,
        scope: RowScope,
    ) -> Result<Self, AgencyReadError> {
        let agent_holder = SystemAgency::get()?.agent_holder;
        Ok(Self {
            agent_holder,
            agents: AgentKinds::of_space_inside_wtxn(wtxn, scope)?,
        })
    }

    /// Whether a holder recorded as `holder` may hold an entity recorded as
    /// `held`. A side with no recorded kind never violates the range.
    ///
    /// - "Writing holds Joanna", Writing a `thing`, Joanna a `person` → refused.
    /// - "The tart holds raspberries", both `thing` → admitted.
    /// - "The ward holds Dr. Imani", the ward with no recorded kind → admitted.
    #[must_use]
    pub fn admits(&self, holder: Option<&str>, held: Option<&str>) -> bool {
        let (Some(holder), Some(held)) = (holder, held) else {
            return true;
        };
        !self.agent_holder || !self.agents.names_agent(held) || self.agents.names_agent(holder)
    }
}

/// What the embedded system schema declares about agents, read once.
#[derive(Debug)]
struct SystemAgency {
    agents: AgentKinds,
    agent_holder: bool,
}

impl SystemAgency {
    fn get() -> Result<Arc<Self>, SystemDeclarationError> {
        static SYSTEM: OnceLock<Result<Arc<SystemAgency>, SystemDeclarationError>> =
            OnceLock::new();
        SYSTEM
            .get_or_init(|| {
                let system = system_declarations()?;
                let schema = system.schema().as_schema();
                let range = HoldingRange::declared(schema, AgentKinds::declared(schema));
                Ok(Arc::new(Self {
                    agents: range.agents,
                    agent_holder: range.agent_holder,
                }))
            })
            .clone()
    }
}

#[cfg(test)]
mod tests;
