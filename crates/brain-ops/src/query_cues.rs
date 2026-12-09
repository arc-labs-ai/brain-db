//! Query cues for PLAN and REASON: every distinct request text embedded once
//! as a query, off the shard's reactor, under the request's wall budget,
//! before the executor is built. The executor never embeds; it reads these.

use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_embed::Dispatcher;
use brain_planner::executor::context::{QueryCue, QueryCues};
use brain_planner::ExecError;

use crate::embedding::{embed_query_batch_reactor_safe, embed_query_reactor_safe};
use crate::error::OpError;

/// A request's text cues after embedding them under its wall budget.
pub enum CuePreparation {
    /// Every distinct text has its cue.
    Ready(QueryCues),
    /// The wall budget ran out before the cues were embedded; nothing executes.
    BudgetExhausted,
}

/// Embeds each distinct text once with `embedder` as a query, without blocking
/// the shard's reactor, and charges the time taken to `wall_budget_ms` in place:
/// on return it holds what is left for execution, and nothing once the budget
/// ran out. One text is a single query embed and several are one batch pass.
/// With no text the budget is untouched and the embedder is not called. An
/// embed that outlives the budget is `BudgetExhausted`; a provider failure is
/// `ExecError::EmbedFailed`.
pub async fn prepare_query_cues(
    embedder: &Arc<dyn Dispatcher>,
    texts: &[&str],
    wall_budget_ms: &mut u32,
) -> Result<CuePreparation, OpError> {
    let mut distinct: Vec<&str> = Vec::with_capacity(texts.len());
    for &text in texts {
        if !distinct.contains(&text) {
            distinct.push(text);
        }
    }
    if distinct.is_empty() {
        return Ok(CuePreparation::Ready(QueryCues::new()));
    }

    let wall_budget = Duration::from_millis(u64::from(*wall_budget_ms));
    let started = Instant::now();
    let embedded = glommio::timer::timeout(wall_budget, async {
        let vectors = match distinct.as_slice() {
            [text] => embed_query_reactor_safe(embedder, text)
                .await
                .map(|vector| vec![vector]),
            _ => embed_query_batch_reactor_safe(embedder, &distinct).await,
        };
        Ok::<_, glommio::GlommioError<()>>(vectors)
    })
    .await;
    let remaining = wall_budget.saturating_sub(started.elapsed());
    *wall_budget_ms = u32::try_from(remaining.as_millis()).unwrap_or(u32::MAX);
    let Ok(vectors) = embedded else {
        *wall_budget_ms = 0;
        return Ok(CuePreparation::BudgetExhausted);
    };
    let vectors = vectors.map_err(ExecError::EmbedFailed)?;
    if vectors.len() != distinct.len() {
        return Err(ExecError::QueryCueInvalid {
            reason: format!(
                "embedder returned {} vectors for {} texts",
                vectors.len(),
                distinct.len()
            ),
        }
        .into());
    }

    let fingerprint = embedder.fingerprint();
    let mut cues = QueryCues::new();
    for (text, vector) in distinct.into_iter().zip(vectors) {
        cues.insert(
            text.to_owned(),
            QueryCue::new(fingerprint, vector.to_vec())?,
        )?;
    }
    Ok(CuePreparation::Ready(cues))
}
