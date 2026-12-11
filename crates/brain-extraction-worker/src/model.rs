mod gliner;

use std::path::Path;

use anyhow::{bail, Result};

use crate::config::Weights;
use crate::ipc::{Failure, Output, Request};
use crate::rss::MemoryBudget;

pub trait ExtractionModel: Send {
    fn extract(&self, request: Request, budget: &MemoryBudget) -> Result<Vec<Output>, Failure>;
}

#[derive(Default)]
pub enum ModelSelection {
    #[default]
    Gliner,
}

impl ModelSelection {
    pub fn parse(name: &str) -> Result<Self> {
        match name {
            gliner::NAME => Ok(Self::Gliner),
            _ => bail!("unsupported extraction model {name}"),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Gliner => gliner::NAME,
        }
    }

    pub fn load(&self, dir: &Path, weights: Weights) -> Result<Box<dyn ExtractionModel>> {
        match self {
            Self::Gliner => Ok(Box::new(gliner::Model::load(dir, weights)?)),
        }
    }
}
