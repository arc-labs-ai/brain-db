//! Exclusive staged persistence and uncertainty ownership for one custody file.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, thiserror::Error)]
pub enum KeyPersistenceError {
    #[error("keystore persistence failed before publication: {0}")]
    BeforePublication(#[source] io::Error),
    #[error("keystore publication directory durability is uncertain: {0}")]
    PublishedUncertain(#[source] io::Error),
    #[error("keystore durability is uncertain; close and reconcile by reopening")]
    ReopenRequired,
}

#[derive(Debug)]
enum Health {
    Ready,
    PublishedUncertain,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FaultPoint {
    Create,
    Write,
    FileSync,
    Rename,
    DirectoryOpen,
    DirectorySync,
}

#[derive(Debug)]
pub struct Persistence {
    path: PathBuf,
    health: Health,
    #[cfg(test)]
    fault: Option<FaultPoint>,
}

impl Persistence {
    /// Reopening never adopts a leftover stage. An existing canonical file is
    /// resynced with its directory before the caller loads and reconciles it.
    pub fn open(path: &Path) -> Result<Self, KeyPersistenceError> {
        let owner = Self {
            path: path.to_path_buf(),
            health: Health::Ready,
            #[cfg(test)]
            fault: None,
        };
        owner
            .inspect_stage()
            .map_err(KeyPersistenceError::BeforePublication)?;
        let directory = owner
            .open_directory()
            .map_err(KeyPersistenceError::BeforePublication)?;
        match fs::symlink_metadata(path) {
            Ok(metadata) if metadata.is_file() => {
                File::open(path)
                    .and_then(|file| file.sync_all())
                    .map_err(KeyPersistenceError::PublishedUncertain)?;
                directory
                    .sync_all()
                    .map_err(KeyPersistenceError::PublishedUncertain)?;
            }
            Ok(_) => {
                return Err(KeyPersistenceError::BeforePublication(io::Error::other(
                    "custody file is not regular",
                )))
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(KeyPersistenceError::BeforePublication(error)),
        }
        Ok(owner)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn require_ready(&self) -> Result<(), KeyPersistenceError> {
        match self.health {
            Health::Ready => Ok(()),
            Health::PublishedUncertain => Err(KeyPersistenceError::ReopenRequired),
        }
    }

    pub fn ready(&self) -> bool {
        self.require_ready().is_ok()
    }

    fn stage(&self) -> PathBuf {
        self.path.with_extension("tmp")
    }

    fn inspect_stage(&self) -> io::Result<()> {
        match fs::symlink_metadata(self.stage()) {
            Ok(_) => Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                "keystore staging artifact requires inspection",
            )),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
        }
    }

    fn open_directory(&self) -> io::Result<File> {
        let path = self
            .path
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        if !fs::symlink_metadata(path)?.is_dir() {
            return Err(io::Error::other("custody parent is not a directory"));
        }
        File::open(path)
    }

    #[cfg(test)]
    pub fn inject(&mut self, fault: Option<FaultPoint>) {
        self.fault = fault;
    }

    #[cfg(test)]
    fn boundary(&self, point: FaultPoint) -> io::Result<()> {
        if self.fault == Some(point) {
            Err(io::Error::other("owned fixture persistence fault"))
        } else {
            Ok(())
        }
    }

    pub fn commit(&mut self, bytes: &[u8]) -> Result<(), KeyPersistenceError> {
        self.require_ready()?;
        let directory = self
            .before_publication(bytes)
            .map_err(KeyPersistenceError::BeforePublication)?;
        if let Err(error) = self.publish(&directory) {
            self.health = Health::PublishedUncertain;
            return Err(KeyPersistenceError::PublishedUncertain(error));
        }
        Ok(())
    }

    /// Flush the directory entry, so a key reported as committed is one a
    /// crash cannot lose.
    fn publish(&self, directory: &File) -> io::Result<()> {
        #[cfg(test)]
        self.boundary(FaultPoint::DirectorySync)?;
        directory.sync_all()
    }

    fn before_publication(&self, bytes: &[u8]) -> io::Result<File> {
        #[cfg(test)]
        self.boundary(FaultPoint::DirectoryOpen)?;
        let directory = self.open_directory()?;
        self.inspect_stage()?;
        match fs::symlink_metadata(&self.path) {
            Ok(metadata) if !metadata.is_file() => {
                return Err(io::Error::other("custody file is not regular"))
            }
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
        #[cfg(test)]
        self.boundary(FaultPoint::Create)?;
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(self.stage())?;
        #[cfg(test)]
        self.boundary(FaultPoint::Write)?;
        file.write_all(bytes)?;
        #[cfg(test)]
        self.boundary(FaultPoint::FileSync)?;
        file.sync_all()?;
        drop(file);
        #[cfg(test)]
        self.boundary(FaultPoint::Rename)?;
        fs::rename(self.stage(), &self.path)?;
        Ok(directory)
    }
}
