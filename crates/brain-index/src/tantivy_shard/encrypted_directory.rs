use std::fmt;
use std::fs::{self, File, Metadata, OpenOptions, TryLockError};
use std::io::{self, BufWriter, Write};
use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::Arc;

use tantivy::directory::error::{DeleteError, LockError, OpenReadError, OpenWriteError};
use tantivy::directory::{
    Directory, DirectoryLock, FileHandle, Lock, TerminatingWrite, WatchCallback, WatchCallbackList,
    WatchHandle, WritePtr,
};
use tantivy::HasLen;

use super::sealed_file::{SealedFile, FORMAT_MARKER};
use super::sealed_writer::SealedWriter;
use super::KeyedLexicalDirectory;
use crate::LexicalFileBinding;

#[derive(Clone)]
pub struct EncryptedDirectory {
    admission: KeyedLexicalDirectory,
    root: Arc<File>,
    root_id: (u64, u64),
    watchers: Arc<WatchCallbackList>,
}

impl EncryptedDirectory {
    /// Opens the admitted directory without creating any files.
    pub fn open(admission: KeyedLexicalDirectory) -> io::Result<Self> {
        let metadata = fs::symlink_metadata(admission.path())?;
        if !metadata.is_dir() {
            return Err(io::Error::new(
                io::ErrorKind::NotADirectory,
                "lexical index path is not a directory",
            ));
        }
        let root = File::open(admission.path())?;
        let root_id = (metadata.dev(), metadata.ino());
        let directory = Self {
            admission,
            root: Arc::new(root),
            root_id,
            watchers: Arc::default(),
        };
        directory.check_root(&directory.root.metadata()?)?;
        Ok(directory)
    }

    fn check_root(&self, metadata: &Metadata) -> io::Result<()> {
        if !metadata.is_dir() || (metadata.dev(), metadata.ino()) != self.root_id {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "lexical index directory was replaced",
            ));
        }
        Ok(())
    }

    fn binding(&self, path: &Path) -> io::Result<LexicalFileBinding> {
        let binding = LexicalFileBinding::new(
            self.admission.identity(),
            self.admission.scope(),
            path,
            FORMAT_MARKER,
            [0; 16],
        )
        .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
        self.check_root(&fs::symlink_metadata(self.admission.path())?)?;
        Ok(binding)
    }

    fn sealed_file(&self, path: &Path) -> io::Result<SealedFile> {
        let binding = self.binding(path)?;
        let physical = self.admission.path().join(path);
        regular_file(&physical)?;
        SealedFile::open(File::open(physical)?, binding, self.admission.cipher())
    }
}

impl fmt::Debug for EncryptedDirectory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EncryptedDirectory")
            .field("admission", &self.admission)
            .finish_non_exhaustive()
    }
}

impl Directory for EncryptedDirectory {
    fn get_file_handle(&self, path: &Path) -> Result<Arc<dyn FileHandle>, OpenReadError> {
        self.sealed_file(path)
            .map(|file| Arc::new(file) as Arc<dyn FileHandle>)
            .map_err(|error| read_error(path, error))
    }

    fn delete(&self, path: &Path) -> Result<(), DeleteError> {
        let result = self
            .binding(path)
            .and_then(|_| fs::remove_file(self.admission.path().join(path)));
        result.map_err(|io_error| {
            if io_error.kind() == io::ErrorKind::NotFound {
                DeleteError::FileDoesNotExist(path.to_path_buf())
            } else {
                DeleteError::IoError {
                    io_error: Arc::new(io_error),
                    filepath: path.to_path_buf(),
                }
            }
        })
    }

    fn exists(&self, path: &Path) -> Result<bool, OpenReadError> {
        let result = self
            .binding(path)
            .and_then(|_| regular_file(&self.admission.path().join(path)));
        match result {
            Ok(_) => Ok(true),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(error) => Err(read_error(path, error)),
        }
    }

    fn open_write(&self, path: &Path) -> Result<WritePtr, OpenWriteError> {
        let binding = self
            .binding(path)
            .map_err(|error| OpenWriteError::wrap_io_error(error, path.to_path_buf()))?;
        let physical = self.admission.path().join(path);
        let file = File::create_new(&physical).map_err(|error| {
            if error.kind() == io::ErrorKind::AlreadyExists {
                OpenWriteError::FileAlreadyExists(path.to_path_buf())
            } else {
                OpenWriteError::wrap_io_error(error, path.to_path_buf())
            }
        })?;
        match SealedWriter::new(file, binding, self.admission.cipher()) {
            Ok(writer) => Ok(BufWriter::new(Box::new(writer))),
            Err(error) => {
                let _ = fs::remove_file(physical);
                Err(OpenWriteError::wrap_io_error(error, path.to_path_buf()))
            }
        }
    }

    fn atomic_read(&self, path: &Path) -> Result<Vec<u8>, OpenReadError> {
        self.sealed_file(path)
            .and_then(|file| file.read_bytes(0..file.len()))
            .map(|bytes| bytes.to_vec())
            .map_err(|error| read_error(path, error))
    }

    fn atomic_write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
        let binding = self.binding(path)?;
        let cipher = self.admission.cipher();
        let staging_id = cipher.new_file_id().map_err(io::Error::other)?;
        let staging = self.admission.path().join(format!(
            ".sealed-{:032x}.tmp",
            u128::from_be_bytes(staging_id)
        ));
        let file = File::create_new(&staging)?;
        let result = (|| {
            let mut writer = SealedWriter::new(file, binding, cipher)?;
            writer.write_all(data)?;
            writer.terminate()?;
            self.check_root(&fs::symlink_metadata(self.admission.path())?)?;
            fs::rename(&staging, self.admission.path().join(path))
        })();
        if result.is_err() {
            let _ = fs::remove_file(staging);
        }
        result?;
        self.sync_directory()?;
        if path == Path::new(super::META_FILE) {
            drop(self.watchers.broadcast());
        }
        Ok(())
    }

    fn acquire_lock(&self, lock: &Lock) -> Result<DirectoryLock, LockError> {
        self.binding(&lock.filepath)
            .map_err(LockError::wrap_io_error)?;
        let path = self.admission.path().join(&lock.filepath);
        match regular_file(&path) {
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(LockError::wrap_io_error(error)),
        }
        let file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(LockError::wrap_io_error)?;
        if lock.is_blocking {
            file.lock().map_err(LockError::wrap_io_error)?;
        } else {
            file.try_lock().map_err(|error| match error {
                TryLockError::WouldBlock => LockError::LockBusy,
                TryLockError::Error(error) => LockError::wrap_io_error(error),
            })?;
        }
        Ok(DirectoryLock::from(Box::new(file)))
    }

    fn sync_directory(&self) -> io::Result<()> {
        self.root.sync_all()
    }

    fn watch(&self, callback: WatchCallback) -> tantivy::Result<WatchHandle> {
        Ok(self.watchers.subscribe(callback))
    }
}

fn regular_file(path: &Path) -> io::Result<()> {
    let metadata = fs::symlink_metadata(path)?;
    if !metadata.is_file() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "lexical index file is not a regular file",
        ));
    }
    Ok(())
}

fn read_error(path: &Path, error: io::Error) -> OpenReadError {
    if error.kind() == io::ErrorKind::NotFound {
        OpenReadError::FileDoesNotExist(path.to_path_buf())
    } else {
        OpenReadError::wrap_io_error(error, path.to_path_buf())
    }
}
