//! Keyset discovery of active space placements.

use std::num::{NonZeroU64, NonZeroUsize};
use std::ops::Bound::{Excluded, Unbounded};

use brain_core::{NamespaceId, SpaceId};
use brain_metadata::{PlacementState, SpacePlacements};
use brain_planner::executor::context::NamespaceStores;

use crate::WorkerError;

#[derive(Clone, Copy)]
pub struct Cursor {
    namespace: NamespaceId,
    after: Option<SpaceId>,
}

pub struct Visit {
    resume: Cursor,
    target: Result<Option<SpaceId>, WorkerError>,
}

impl Cursor {
    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }
}

impl Visit {
    pub fn resume(&self) -> Cursor {
        self.resume
    }

    pub fn target(self) -> Result<Option<SpaceId>, WorkerError> {
        self.target
    }
}

pub fn discover(stores: &NamespaceStores, cursor: Option<Cursor>) -> Option<Visit> {
    let catalog = stores.catalog();
    let namespaces = catalog.snapshot();
    let (namespace, after) = match cursor {
        Some(Cursor {
            namespace,
            after: Some(after),
        }) if namespaces.contains_key(&namespace) => (namespace, Some(after)),
        previous => {
            let lower = previous.map_or(NamespaceId::SYSTEM, |cursor| cursor.namespace);
            let (&namespace, _) = namespaces.range((Excluded(lower), Unbounded)).next()?;
            (namespace, None)
        }
    };
    let mut resume = Cursor {
        namespace,
        after: None,
    };
    let target = (|| {
        let Some(paths) = catalog.lookup(namespace) else {
            return Ok(None);
        };
        match std::fs::symlink_metadata(paths.metadata_db()) {
            Ok(metadata) if metadata.is_file() => {}
            Ok(_) => return Err(scan_error("namespace control path is not a file")),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(scan_error(error)),
        }
        let control = stores.get(namespace).map_err(scan_error)?;
        let placements = SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
            .map_err(scan_error)?;
        let (rows, next_after) = placements
            .catalog_page(after, NonZeroUsize::MIN)
            .map_err(scan_error)?
            .into_parts();
        resume.after = next_after;
        Ok(rows.into_iter().find_map(|row| {
            matches!(row.state(), PlacementState::Active(_))
                .then(|| row.intent().identity().space())
        }))
    })();
    Some(Visit { resume, target })
}

fn scan_error(error: impl std::fmt::Display) -> WorkerError {
    WorkerError::Ops(format!("placement scan: {error}"))
}
