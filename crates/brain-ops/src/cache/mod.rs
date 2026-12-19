//! Model-bound result caching for repeated reads.
//!
//! Cue vectors are cached by `brain_embed::CueCache`, one row per namespace,
//! credential, model, role and text. The cue module holds only an index model
//! binding; ranked ids and their space tips live here.

pub mod cue;
pub mod result;
pub mod tier;
