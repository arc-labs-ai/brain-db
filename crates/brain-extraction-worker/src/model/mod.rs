mod gliner;

use std::path::Path;

use anyhow::{bail, Result};
use tokio::sync::watch;

use crate::protocol::{Failure, Output, Request};
use crate::runtime::MemoryBudget;

pub struct BatchProgress(watch::Sender<()>);

impl BatchProgress {
    pub fn new(sender: watch::Sender<()>) -> Self {
        Self(sender)
    }

    pub fn window_completed(&self) {
        self.0.send_replace(());
    }

    pub fn check_connected(&self) -> Result<(), Failure> {
        if self.0.is_closed() {
            return Err(Failure::internal());
        }
        Ok(())
    }
}

pub trait ExtractionModel: Send {
    fn extract(
        &self,
        request: Request,
        budget: &MemoryBudget,
        progress: &BatchProgress,
    ) -> Result<Vec<Output>, Failure>;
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

    pub fn load(&self, dir: &Path) -> Result<Box<dyn ExtractionModel>> {
        match self {
            Self::Gliner => Ok(Box::new(gliner::Model::load(dir)?)),
        }
    }
}
