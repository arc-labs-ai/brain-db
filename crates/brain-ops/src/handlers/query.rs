//! Query plan introspection for an admitted space generation.

use brain_protocol::{
    QueryExplainRequest, QueryExplainResponse, RecallRequest, RetrieverSelectionWire,
};

use crate::error::OpError;

/// Max entries in `RetrieverSelectionWire::Explicit(_)`: one per retrieval
/// lane a caller can name.
pub const MAX_EXPLICIT_RETRIEVERS: usize = 3;

/// Max entries in a `session_filter`. The list is rescanned for every HNSW
/// node the vector lane visits and expands into one term query per id in the
/// lexical lane, so its length multiplies the cost of the whole read. Matches
/// the bound RECALL applies to the same field.
pub const MAX_SESSION_FILTER: usize = 1024;

/// Lower the exact passage plan for the admitted generation against the
/// statistics RECALL plans with, the cue's term document frequency included. The
/// plan carries row estimates and its cost, and a plan RECALL would refuse is
/// refused with the same error. `keys(None)` opens the space key. With `memory` the
/// memory-vector lane shows the access path RECALL would choose now.
pub fn handle_query_explain<K: brain_metadata::SubjectDataKeys>(
    req: QueryExplainRequest,
    resident: &brain_planner::executor::ResidentSpaceRead,
    memory: Option<crate::handlers::recall::MemoryVectorAccess<'_>>,
    deadline: std::time::Instant,
    keys: impl FnOnce(Option<brain_core::SubjectId>) -> Result<K, brain_metadata::GenerationKeyError>,
) -> Result<QueryExplainResponse, OpError> {
    let query = req.query;
    if let RetrieverSelectionWire::Explicit(lanes) = &query.retrievers {
        if lanes.len() > MAX_EXPLICIT_RETRIEVERS {
            return Err(OpError::InvalidRequest(format!(
                "explicit retriever list exceeds {MAX_EXPLICIT_RETRIEVERS} entries",
            )));
        }
        return Err(OpError::InvalidRequest(
            "QUERY_EXPLAIN requires Auto retriever selection".into(),
        ));
    }
    if !query.kind_filter.is_empty()
        || !query.predicate_filter.is_empty()
        || query.time_filter.is_some()
        || query.as_of_record_time_unix_nanos.is_some()
        || query.confidence_min.is_some()
        || query.include_tombstoned
        || query.include_superseded
        || query.fusion_config.is_some()
    {
        return Err(OpError::InvalidRequest(
            "QUERY_EXPLAIN requires exact passage options without statement filters or fusion overrides"
                .into(),
        ));
    }
    let recall = RecallRequest {
        cue_text: query.text,
        subject_name: String::new(),
        max_results: query.limit,
        confidence_threshold: 0.0,
        session_filter: query.session_filter,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state: Default::default(),
        salience_floor: 0.0,
        include_edges: false,
        include_graph: query.entity_anchor.is_some(),
        include_text: true,
        txn_id: None,
        trace: false,
        act_as: None,
        scope: Default::default(),
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    };
    crate::handlers::recall::explain_resident_recall_with_stats(
        recall,
        resident.identity(),
        deadline,
        |cue| {
            let stats = crate::handlers::recall::resident_recall_stats(resident, cue, keys)?;
            Ok(match memory {
                Some(memory) => stats.with_vector_access(memory.stats(deadline)),
                None => stats,
            })
        },
    )
}
