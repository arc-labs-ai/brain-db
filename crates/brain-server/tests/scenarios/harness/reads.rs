//! Reads of a scenario's space and the structural views assertions use:
//! entities by name, claims by the entities they join, relations, graph
//! walks, stored assertions and traced recalls. Nothing here compares the
//! wording a composer chose for a predicate.

use std::collections::BTreeSet;

use brain_core::nodes::assertion_derivation::{ComposeFailure, OpenedRole};
use brain_core::nodes::Polarity;
use brain_metadata::open_reference::{OpenReferenceKey, OpenReferences};
use brain_metadata::tables::entity::{ENTITIES_TABLE, ENTITY_DESCRIPTION_KEYS_TABLE};
use brain_metadata::tables::entity_mention::{
    InventoryBudget, InventoryMatch, ScopedRecallInventory,
};
use brain_metadata::{EntityKeys, EntityStanding, RowScope};
use brain_protocol::ops::assertion_read::{AssertionInspectView, ComposeReceiptView};
use brain_protocol::ops::memory::{
    EventOperatorWire, EventResultWire, PremiseWire, RecallRelevanceWire, RecallTraceLane,
};
use brain_protocol::{
    ClaimStateWire, EntityListRequest, EntityView, MemoryInspectRequest, RecallDegradedWire,
    RecallRequest, RecallResponseFrame, RecallScopeWire, RelationListFromRequest,
    RelationTraverseRequest, RelationTraverseResponseFrame, RelationView, RequestBody,
    ResolvedCell, ResponseBody, StatementHistoryRequest, StatementListRequest, StatementObjectWire,
    StatementView, ValidityFilterWire, WantWire,
};
use redb::ReadableTable;
use serde_json::Value;

use super::lab::{Lab, SPACE, SUBJECT};
use crate::support_derived::Space;

pub type EntityId = [u8; 16];

/// Which way a graph walk follows relations from its start.
#[derive(Clone, Copy, Debug)]
pub enum Direction {
    Outgoing = 0,
    Incoming = 1,
    Both = 2,
}

/// A graph walk's answer: every path as the entities it visits in order.
#[derive(Debug)]
pub struct Walk {
    pub frame: RelationTraverseResponseFrame,
}

impl Walk {
    /// Every entity the walk reached, its start excluded.
    pub fn reached(&self) -> BTreeSet<EntityId> {
        self.frame
            .paths
            .iter()
            .flat_map(|path| path.steps.iter())
            .flat_map(|step| [step.from, step.to])
            .collect()
    }

    /// Each path as the sequence of entities it visits from the start.
    pub fn paths(&self, start: EntityId) -> Vec<Vec<EntityId>> {
        self.frame
            .paths
            .iter()
            .map(|path| {
                let mut at = start;
                let mut visited = vec![start];
                for step in &path.steps {
                    let next = if step.from == at { step.to } else { step.from };
                    visited.push(next);
                    at = next;
                }
                visited
            })
            .collect()
    }

    /// Whether some path visits `hops` in order right after the start.
    pub fn has_path(&self, start: EntityId, hops: &[EntityId]) -> bool {
        self.paths(start)
            .iter()
            .any(|path| path.len() > hops.len() && path[1..=hops.len()] == *hops)
    }
}

/// A traced recall's answer.
#[derive(Debug)]
pub struct Recalled {
    pub frame: RecallResponseFrame,
}

impl Recalled {
    pub fn ids(&self) -> Vec<u128> {
        self.frame
            .memories
            .iter()
            .map(|hit| hit.memory_id)
            .collect()
    }

    /// The one-based rank of `memory`, if returned.
    pub fn rank(&self, memory: u128) -> Option<usize> {
        self.ids()
            .iter()
            .position(|id| *id == memory)
            .map(|index| index + 1)
    }

    pub fn relevance(&self) -> RecallRelevanceWire {
        self.frame.relevance
    }

    pub fn degraded(&self) -> Option<RecallDegradedWire> {
        self.frame.degraded
    }

    /// The recall's premise judgement; `None` when the cue was not checked.
    pub fn premise(&self) -> Option<&PremiseWire> {
        self.frame.premise.as_ref()
    }

    /// The lanes whose candidates ranked `memory`, by the trace.
    pub fn lanes_of(&self, memory: u128) -> BTreeSet<String> {
        self.frame
            .trace
            .as_ref()
            .and_then(|trace| trace.diagnostics.multihop.as_ref())
            .and_then(|multihop| multihop.ranks.as_ref())
            .map(|ranks| {
                ranks
                    .rows
                    .iter()
                    .filter(|row| row.memory_id == memory && row.raw_rank.is_some())
                    .filter_map(|row| row.lane.map(lane_name))
                    .collect()
            })
            .unwrap_or_default()
    }

    /// Whether `lane` ranked `memory` in this recall.
    pub fn lane_ranked(&self, lane: RecallTraceLane, memory: u128) -> bool {
        self.lanes_of(memory).contains(&lane_name(lane))
    }

    /// Panics unless `memory` is returned within the first `top`.
    pub fn assert_within(&self, memory: u128, top: usize) {
        assert!(
            self.rank(memory).is_some_and(|rank| rank <= top),
            "memory {memory} is not in the top {top}: {:?}\nlanes: {:?}\nrelevance: {:?}",
            self.ids(),
            self.lanes_of(memory),
            self.frame.relevance
        );
    }

    /// Panics if `memory` is returned at all.
    pub fn assert_absent(&self, memory: u128) {
        assert!(
            self.rank(memory).is_none(),
            "memory {memory} is returned: {:?}",
            self.ids()
        );
    }
}

pub fn lane_name(lane: RecallTraceLane) -> String {
    format!("{lane:?}")
}

/// A recall request for `cue` in `space`, traced, as a client sends it.
pub fn recall_request(space: Space, cue: &str) -> RecallRequest {
    RecallRequest {
        scope: RecallScopeWire::Space,
        trace: true,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 10,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state: Default::default(),
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: true,
        txn_id: None,
        act_as: space.act_as(SUBJECT),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    }
}

/// Whether `entity` is named `name` by its canonical name or an alias,
/// ignoring case. A name that only contains `name` is another entity.
pub fn is_named(entity: &EntityView, name: &str) -> bool {
    entity
        .canonical_name
        .iter()
        .chain(entity.aliases.iter())
        .any(|spelling| spelling.eq_ignore_ascii_case(name))
}

/// The entity a statement's object names, if it names one.
/// The product's subject lookup of `words` on one read pin.
fn findable_on(
    scope: RowScope,
    txn: &redb::ReadTransaction,
    keys: &dyn EntityKeys,
    words: &str,
) -> InventoryMatch<brain_core::EntityId> {
    let inventory = ScopedRecallInventory::new(txn, scope, keys, &|_, _| true, &|_| true);
    let mut budget = InventoryBudget::new(256, 16_384, 128);
    inventory
        .lookup_subjects(words, &mut budget)
        .expect("recall's subject lookup reads")
}

/// The live entities holding the description `words` scoped to a live
/// entity, and the open entities waiting under it, unscoped or scoped to a
/// live entity.
fn described_on(
    scope: RowScope,
    txn: &redb::ReadTransaction,
    keys: &dyn EntityKeys,
    words: &str,
    live: &BTreeSet<EntityId>,
) -> BTreeSet<EntityId> {
    let open = OpenReferences::open(txn).ok();
    let holders = match txn.open_table(ENTITY_DESCRIPTION_KEYS_TABLE) {
        Ok(table) => Some(table),
        Err(redb::TableError::TableDoesNotExist(_)) => None,
        Err(error) => panic!("open the description keys: {error}"),
    };
    let (ns, space) = (scope.namespace_id, scope.space_id_bytes);
    let generation = brain_metadata::entity::rotation::TagSnapshot::tag_generation(txn, scope)
        .expect("read the space's tag generation");
    let mut found = BTreeSet::new();
    let anchors = std::iter::once(None).chain(
        live.iter()
            .map(|anchor| Some(brain_core::EntityId::from_bytes(*anchor))),
    );
    for anchor in anchors {
        let Some(key) = OpenReferenceKey::anchored_description(keys, generation, words, anchor)
            .expect("the space key is loaded")
        else {
            return found;
        };
        if let Some(open) = &open {
            let waiting = open
                .matching(scope, key, 64)
                .expect("read the open references");
            found.extend(waiting.entities().iter().map(|id| id.to_bytes()));
        }
        if let (Some(table), Some(_)) = (&holders, anchor) {
            let tag = key.tag();
            for entry in table
                .range((ns, space, tag, [0; 16])..=(ns, space, tag, [0xFF; 16]))
                .expect("read the description keys")
            {
                found.insert(entry.expect("a description key").0.value().3);
            }
        }
    }
    found.retain(|id| live.contains(id));
    found
}

pub fn object_entity(statement: &StatementView) -> Option<EntityId> {
    match &statement.object {
        StatementObjectWire::EntityRef(entity) => Some(*entity),
        _ => None,
    }
}

/// Whether a statement is the current, affirmed value of its cell.
pub fn is_current(statement: &StatementView) -> bool {
    statement.state == ClaimStateWire::Current && !statement.tombstoned
}

pub fn is_affirmed(statement: &StatementView) -> bool {
    statement.polarity == Polarity::Positive
}

/// Whether a relation's validity window is still open.
pub fn is_open(relation: &RelationView) -> bool {
    matches!(relation.valid_to_unix_nanos, 0 | u64::MAX)
}

impl Lab {
    /// Every live entity of the space.
    pub async fn entities(&mut self) -> Vec<EntityView> {
        self.entities_in(SPACE).await
    }

    pub async fn entities_in(&mut self, space: Space) -> Vec<EntityView> {
        let mut out = Vec::new();
        let mut cursor = Vec::new();
        loop {
            let (_, body) = self
                .client
                .call(RequestBody::EntityList(EntityListRequest {
                    entity_type_id: 0,
                    name_prefix: String::new(),
                    kind: String::new(),
                    mention_count_min: 0,
                    include_tombstoned: false,
                    include_merged: false,
                    limit: 200,
                    cursor,
                    act_as: space.act_as(SUBJECT),
                }))
                .await;
            let ResponseBody::EntityList(page) = body else {
                panic!("ENTITY_LIST {space:?} failed: {body:?}");
            };
            out.extend(page.items.into_iter().map(|item| item.entity));
            if page.next_cursor.is_empty() {
                return out;
            }
            cursor = page.next_cursor;
        }
    }

    /// The live entities whose canonical name or an alias is `name`, ignoring
    /// case: the labels the entity list shows, an open entity's display
    /// label included.
    pub async fn entities_named(&mut self, name: &str) -> Vec<EntityView> {
        self.entities()
            .await
            .into_iter()
            .filter(|entity| is_named(entity, name))
            .collect()
    }

    /// The one live entity `words` refer to, as recall's subject lookup
    /// finds it ([`Self::referents`]); panics on none or several.
    pub async fn entity(&mut self, words: &str) -> EntityView {
        let found = self.referents(words).await;
        let all = self.entities().await;
        let referred: Vec<EntityView> = all
            .iter()
            .filter(|entity| found.contains(&entity.entity_id))
            .cloned()
            .collect();
        assert_eq!(
            referred.len(),
            1,
            "exactly one entity is referred to as {words:?}: {referred:?}\nall: {:?}",
            all.iter()
                .map(|entity| (&entity.canonical_name, &entity.aliases, &entity.kind))
                .collect::<Vec<_>>()
        );
        referred.into_iter().next().expect("one entity")
    }

    /// The live entities `words` refer to, the way the product finds a
    /// referent: by the canonical name or an alias the entity list shows,
    /// else by name, confirmed alias, the one entity a memory stated the
    /// spelling for, or the one confirmed entity holding the description
    /// ([`brain_metadata::tables::entity_mention::ScopedRecallInventory::lookup_subjects`]);
    /// else the entities holding the description scoped to a live entity
    /// (its holder), and the open entities waiting under the description,
    /// unscoped or scoped to a live entity. Empty when nothing is referred to.
    pub async fn referents(&mut self, words: &str) -> BTreeSet<EntityId> {
        let entities = self.entities().await;
        let named: BTreeSet<EntityId> = entities
            .iter()
            .filter(|entity| is_named(entity, words))
            .map(|entity| entity.entity_id)
            .collect();
        if !named.is_empty() {
            return named;
        }
        let live: BTreeSet<EntityId> = entities.iter().map(|entity| entity.entity_id).collect();
        let words = words.to_owned();
        self.with_live_records(SPACE, move |scope, txn, keys| {
            let Some(scope) = scope else {
                return BTreeSet::new();
            };
            match findable_on(scope, txn, keys, &words) {
                InventoryMatch::Unique(id) => return [id.to_bytes()].into(),
                InventoryMatch::Ambiguous(ids) => {
                    return ids.into_iter().map(|id| id.to_bytes()).collect();
                }
                InventoryMatch::Unknown | InventoryMatch::Exhausted => {}
            }
            described_on(scope, txn, keys, &words, &live)
        })
    }

    /// What the product's name lookup finds for `words`: a name, a
    /// confirmed alias, a stated spelling or a confirmed description holder.
    pub fn findable(&self, words: &str) -> InventoryMatch<brain_core::EntityId> {
        let words = words.to_owned();
        self.with_live_records(SPACE, move |scope, txn, keys| match scope {
            Some(scope) => findable_on(scope, txn, keys, &words),
            None => InventoryMatch::Unknown,
        })
    }

    /// The standing of the live entity `entity`.
    pub fn standing(&self, entity: EntityId) -> EntityStanding {
        self.with_live_records(SPACE, move |_, txn, _| {
            let rows = txn
                .open_table(ENTITIES_TABLE)
                .expect("open the entities table");
            let row = rows
                .get(&entity)
                .expect("read an entity row")
                .map(|row| row.value());
            EntityStanding::of_row(row.as_ref())
        })
    }

    /// Every claim of the space, superseded, contested and retracted ones
    /// included.
    pub async fn statements(&mut self) -> Vec<StatementView> {
        self.statements_in(SPACE).await
    }

    pub async fn statements_in(&mut self, space: Space) -> Vec<StatementView> {
        let mut out = Vec::new();
        let mut cursor = Vec::new();
        loop {
            let (_, body) = self
                .client
                .call(RequestBody::StatementList(StatementListRequest {
                    subject: [0; 16],
                    predicate: String::new(),
                    kind: 0,
                    min_confidence: 0.0,
                    time_range_start_unix_nanos: 0,
                    time_range_end_unix_nanos: 0,
                    only_current: false,
                    include_tombstoned: true,
                    limit: 200,
                    cursor,
                    act_as: space.act_as(SUBJECT),
                }))
                .await;
            let ResponseBody::StatementList(page) = body else {
                panic!("STATEMENT_LIST {space:?} failed: {body:?}");
            };
            out.extend(page.items);
            if page.next_cursor.is_empty() {
                return out;
            }
            cursor = page.next_cursor;
        }
    }

    /// The claims whose subject is `subject` and whose object is the
    /// entity `object`.
    pub async fn claims_between(
        &mut self,
        subject: EntityId,
        object: EntityId,
    ) -> Vec<StatementView> {
        self.statements()
            .await
            .into_iter()
            .filter(|statement| {
                statement.subject == subject && object_entity(statement) == Some(object)
            })
            .collect()
    }

    /// The claims whose subject is `subject`.
    pub async fn claims_of(&mut self, subject: EntityId) -> Vec<StatementView> {
        self.statements()
            .await
            .into_iter()
            .filter(|statement| statement.subject == subject)
            .collect()
    }

    /// The versions of the chain `anchor` belongs to.
    pub async fn history(&mut self, anchor: [u8; 16]) -> Vec<StatementView> {
        let (_, body) = self
            .client
            .call(RequestBody::StatementHistory(StatementHistoryRequest {
                anchor_id: anchor,
                include_tombstoned: true,
                limit: 64,
                cursor: Vec::new(),
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        match body {
            ResponseBody::StatementHistory(page) => page.items,
            other => panic!("STATEMENT_HISTORY failed: {other:?}"),
        }
    }

    /// The relations stored from `entity`, superseded ones included.
    pub async fn relations_from(&mut self, entity: EntityId) -> Vec<RelationView> {
        let (_, body) = self
            .client
            .call(RequestBody::RelationListFrom(RelationListFromRequest {
                from_entity: entity,
                relation_type_filter: String::new(),
                label_filter: String::new(),
                validity: ValidityFilterWire::Any,
                include_superseded: true,
                include_tombstoned: false,
                limit: 200,
                cursor: Vec::new(),
                act_as: SPACE.act_as(SUBJECT),
            }))
            .await;
        match body {
            ResponseBody::RelationListFrom(page) => page.items,
            other => panic!("RELATION_LIST_FROM failed: {other:?}"),
        }
    }

    /// The relations stored between `a` and `b`, either way round.
    pub async fn relations_between(&mut self, a: EntityId, b: EntityId) -> Vec<RelationView> {
        let mut out: Vec<_> = self
            .relations_from(a)
            .await
            .into_iter()
            .filter(|relation| relation.to_entity == b)
            .collect();
        out.extend(
            self.relations_from(b)
                .await
                .into_iter()
                .filter(|relation| relation.to_entity == a),
        );
        out
    }

    /// A walk of current relations from `start`.
    pub async fn walk(&mut self, start: EntityId, direction: Direction, depth: u32) -> Walk {
        self.walk_in(SPACE, start, direction, depth).await
    }

    pub async fn walk_in(
        &mut self,
        space: Space,
        start: EntityId,
        direction: Direction,
        depth: u32,
    ) -> Walk {
        let (_, body) = self
            .client
            .call(RequestBody::RelationTraverse(RelationTraverseRequest {
                start_entity: start,
                relation_types: Vec::new(),
                labels: Vec::new(),
                direction: direction as u8,
                max_depth: depth,
                max_nodes: 200,
                validity: ValidityFilterWire::Any,
                include_superseded: false,
                include_qualified: false,
                act_as: space.act_as(SUBJECT),
            }))
            .await;
        match body {
            ResponseBody::RelationTraverse(frame) => Walk { frame },
            other => panic!("RELATION_TRAVERSE failed: {other:?}"),
        }
    }

    /// The memory's stored assertions, each as its wire JSON.
    pub async fn assertions(&mut self, memory: u128) -> Vec<Value> {
        self.assertions_in(SPACE, memory).await
    }

    /// The stored assertions of `memory` written into `space`.
    pub async fn assertions_in(&mut self, space: Space, memory: u128) -> Vec<Value> {
        self.inspected(space, memory)
            .await
            .as_ref()
            .map(|view| {
                view.assertions()
                    .iter()
                    .map(|row| {
                        // Assertion ids hold u128 memory ids, which a JSON
                        // value holds only as text read back as a float.
                        let text = serde_json::to_string(row).expect("an assertion row serializes");
                        serde_json::from_str(&text).expect("an assertion row reads back")
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    /// The roles the facts of `memory` kept open, as its receipt lists them.
    pub async fn opened_roles(&mut self, memory: u128) -> Vec<OpenedRole> {
        let Some(view) = self.inspected(SPACE, memory).await else {
            return Vec::new();
        };
        match view.receipt.map(|receipt| receipt.compose) {
            Some(ComposeReceiptView::Completed { opened, .. }) => {
                opened.rows().iter().map(|row| row.0.clone()).collect()
            }
            _ => Vec::new(),
        }
    }

    /// The composition failure the receipt of `memory` keeps, when its
    /// compose stage failed.
    pub async fn compose_failure(&mut self, memory: u128) -> Option<ComposeFailure> {
        let view = self.inspected(SPACE, memory).await?;
        match view.receipt?.compose {
            ComposeReceiptView::Failed(failure) => Some(failure),
            _ => None,
        }
    }

    async fn inspected(&mut self, space: Space, memory: u128) -> Option<AssertionInspectView> {
        let (_, body) = self
            .client
            .call(RequestBody::MemoryInspect(MemoryInspectRequest {
                limit: None,
                cursors: Default::default(),
                memory_id: memory,
                act_as: space.act_as(SUBJECT),
                trace: true,
                section_limit: None,
                as_of: None,
                include: Vec::new(),
            }))
            .await;
        let ResponseBody::MemoryInspect(inspected) = body else {
            panic!("MEMORY_INSPECT {memory} failed: {body:?}");
        };
        inspected.assertion_inspect
    }

    pub async fn retract_claim(&mut self, claim: [u8; 16]) {
        let permissions =
            brain_metadata::api_keys::bits::FULL | brain_metadata::api_keys::bits::RESOLVE;
        let mut client = self.space_client(SPACE, permissions).await;
        let (_, response) = client
            .call(RequestBody::StatementRetract(
                brain_protocol::StatementRetractRequest {
                    statement_id: claim,
                    reason: brain_core::TombstoneReason::UserRequest.as_u8(),
                    reason_message: String::new(),
                    act_as: None,
                },
            ))
            .await;
        assert!(
            matches!(response, ResponseBody::StatementRetract(_)),
            "{response:?}"
        );
    }

    /// A traced recall of `cue` in the scenario's space.
    pub async fn recall(&mut self, cue: &str) -> Recalled {
        self.recall_with(recall_request(SPACE, cue)).await
    }

    /// A traced recall of `cue` as the record stood at `as_of`.
    pub async fn recall_as_of(&mut self, cue: &str, as_of: u64) -> Recalled {
        let mut request = recall_request(SPACE, cue);
        request.as_of_record_time_unix_nanos = Some(as_of);
        self.recall_with(request).await
    }

    pub fn cell_request(cell: ResolvedCell, cutoff: Option<u64>) -> RecallRequest {
        let mut request = recall_request(SPACE, "");
        request.want = Some(WantWire::Set);
        request.resolved_cell = Some(cell);
        request.as_of_record_time_unix_nanos = cutoff;
        request
    }

    pub async fn recall_with(&mut self, request: RecallRequest) -> Recalled {
        let cue = request.cue_text.clone();
        let (opcode, body) = self.client.call(RequestBody::Recall(request)).await;
        assert_eq!(
            opcode,
            brain_protocol::Opcode::RecallResp.as_u16(),
            "native RECALL opcode"
        );
        match body {
            ResponseBody::Recall(frame) => Recalled { frame },
            other => panic!("RECALL {cue:?} failed: {other:?}"),
        }
    }
}

impl Lab {
    pub async fn recall_cell(&mut self, cell: ResolvedCell, cutoff: Option<u64>) -> Recalled {
        self.recall_with(Self::cell_request(cell, cutoff)).await
    }

    pub async fn recall_event(&mut self, operator: EventOperatorWire) -> EventResultWire {
        let mut request = recall_request(SPACE, "");
        request.event_operator = Some(operator);
        let result = self.recall_with(request).await.frame;
        assert!(
            result.claims.is_empty(),
            "evidence projection: event response contains claims"
        );
        assert!(
            result.cell.is_none(),
            "evidence projection: event response contains a cell"
        );
        result.event_result.expect("native event result")
    }
}
