//! Scenario suite: every Brain write stage, index and linkage exercised by
//! table-driven scenarios with recorded composer replies, offline.
//!
//! A scenario is a list of memories, the composer reply recorded for each (no
//! model in the loop), and expectations over the structure Brain stores and
//! the answers it gives. Each module holds one concern and runs alone:
//! `cargo test -p brain-server --test scenarios -- <module>::`.

#![cfg(target_os = "linux")]

use brain_server::config;

mod support_derived;
mod support_harness;

#[path = "scenarios/fixtures.rs"]
mod fixtures;
#[path = "scenarios/harness/mod.rs"]
mod harness;

#[path = "scenarios/binding.rs"]
mod binding;
#[path = "scenarios/domains.rs"]
mod domains;
#[path = "scenarios/entities.rs"]
mod entities;
#[path = "scenarios/failure.rs"]
mod failure;
#[path = "scenarios/holding_premise.rs"]
mod holding_premise;
#[path = "scenarios/holdings.rs"]
mod holdings;
#[path = "scenarios/indexes.rs"]
mod indexes;
#[path = "scenarios/ladder.rs"]
mod ladder;
#[path = "scenarios/premise.rs"]
mod premise;
#[path = "scenarios/query_engine.rs"]
mod query_engine;
#[path = "scenarios/recall.rs"]
mod recall;
#[path = "scenarios/references.rs"]
mod references;
#[path = "scenarios/relations_graph.rs"]
mod relations_graph;
#[path = "scenarios/stages.rs"]
mod stages;
#[path = "scenarios/time.rs"]
mod time;
#[path = "scenarios/truth.rs"]
mod truth;

#[path = "scenarios/typed_paths.rs"]
mod typed_paths;
