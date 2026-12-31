//! The scenario harness: a scenario is a list of memories, the composer reply
//! recorded for each (no model in the loop), and expectations over what Brain
//! stores and answers. See `.work/kb/brain-db/tests.md` ("how to add a
//! scenario").
// The DSL offers builders and reads for every scenario shape, and no single
// module of the binary uses all of them.
#![allow(dead_code)]

pub mod composer;
pub mod embedder;
pub mod facts;
pub mod lab;
pub mod measured;
pub mod reads;

pub use composer::Reply;
pub use facts::{Composition, Fact, Kind, Role, Time, Values};
pub use lab::{noon_nanos, Lab, Memory, Setup, WriteEnd, Written, OTHER, SPACE};
pub use reads::{is_affirmed, is_current, is_open, object_entity, Direction, Recalled};
