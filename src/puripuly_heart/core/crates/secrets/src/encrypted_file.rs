use std::{
    fs::{self, File, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
};

use base64::{
    Engine,
    engine::general_purpose::{STANDARD, URL_SAFE},
};
use fernet::Fernet;
use puripuly_base::{Failure, FailureCategory};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use zeroize::Zeroizing;

use crate::{Secret, entries::Entries, failure};

const ANY_TIME: u64 = u64::MAX / 2;

pub(crate) struct EncryptedFile {
    path: PathBuf,
    passphrase: Secret,
    salt: String,
    cipher: Fernet,
}

pub(crate) struct FileLock(File);

pub(crate) struct LockedFile<'a> {
    path: &'a Path,
    cipher: &'a Fernet,
    document: Document,
    _lock: FileLock,
}

#[derive(Deserialize, Serialize)]
struct Document {
    version: Value,
    salt: String,
    items: Map<String, Value>,
    #[serde(flatten)]
    rest: Map<String, Value>,
}

impl EncryptedFile {
    pub(crate) fn open(path: PathBuf, passphrase: Secret) -> Result<Self, Failure> {
        if let Some(directory) = path.parent() {
            fs::create_dir_all(directory).map_err(|error| storage("open", &error))?;
        }
        let _lock = FileLock::acquire(&beside(&path, ".lock"))?;
        let document = match read(&path)? {
            Some(document) => document,
            None => {
                let mut salt = [0; 16];
                getrandom::fill(&mut salt).map_err(|_| {
                    failure("open", "random_unavailable", FailureCategory::Internal)
                })?;
                let document = Document {
                    version: 1.into(),
                    salt: STANDARD.encode(salt),
                    items: Map::new(),
                    rest: Map::new(),
                };
                write(&path, &document)?;
                document
            }
        };
        let cipher = cipher(&passphrase, &document.salt)?;
        Ok(Self {
            path,
            passphrase,
            salt: document.salt,
            cipher,
        })
    }

    pub(crate) fn lock(&mut self) -> Result<LockedFile<'_>, Failure> {
        let _lock = FileLock::acquire(&beside(&self.path, ".lock"))?;
        let document = read(&self.path)?
            .ok_or_else(|| failure("read", "secrets_file_missing", FailureCategory::Persistence))?;
        if document.salt != self.salt {
            self.cipher = cipher(&self.passphrase, &document.salt)?;
            self.salt.clone_from(&document.salt);
        }
        Ok(LockedFile {
            path: &self.path,
            cipher: &self.cipher,
            document,
            _lock,
        })
    }

    pub(crate) fn lock_identity(&self) -> Result<FileLock, Failure> {
        let path = fs::canonicalize(&self.path).map_err(|error| storage("lock", &error))?;
        FileLock::acquire(&beside(&path, ".identity.lock"))
    }
}

impl FileLock {
    fn acquire(path: &Path) -> Result<Self, Failure> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(|error| storage("lock", &error))?;
        file.lock().map_err(|error| storage("lock", &error))?;
        Ok(Self(file))
    }
}

impl Drop for FileLock {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}

impl Entries for LockedFile<'_> {
    fn get(&mut self, name: &str) -> Result<Option<Secret>, Failure> {
        let unreadable = || failure("get", "secret_undecodable", FailureCategory::Persistence);
        let token = match self.document.items.get(name) {
            None | Some(Value::Null) => return Ok(None),
            Some(value) => value.as_str().ok_or_else(unreadable)?,
        };
        let plain = self
            .cipher
            .decrypt_at_time(token, None, ANY_TIME)
            .map(Zeroizing::new)
            .map_err(|_| unreadable())?;
        let text = std::str::from_utf8(&plain).map_err(|_| unreadable())?;
        Ok(Some(Secret::from(text.to_owned())))
    }

    fn set(&mut self, name: &str, value: &Secret) -> Result<(), Failure> {
        let token = self.cipher.encrypt(value.expose().as_bytes());
        self.document.items.insert(name.to_owned(), token.into());
        write(self.path, &self.document)
    }

    fn delete(&mut self, name: &str) -> Result<(), Failure> {
        if self.document.items.shift_remove(name).is_none() {
            return Ok(());
        }
        write(self.path, &self.document)
    }
}

fn cipher(passphrase: &Secret, salt: &str) -> Result<Fernet, Failure> {
    let malformed = || {
        failure(
            "read",
            "secrets_file_malformed",
            FailureCategory::Persistence,
        )
    };
    let salt = STANDARD.decode(salt).map_err(|_| malformed())?;
    let parameters = scrypt::Params::new(14, 8, 1).expect("fixed scrypt parameters are valid");
    let mut key = Zeroizing::new([0; 32]);
    scrypt::scrypt(
        passphrase.expose().as_bytes(),
        &salt,
        &parameters,
        &mut *key,
    )
    .expect("a 32-byte key is a valid scrypt output");
    Ok(Fernet::new(&Zeroizing::new(URL_SAFE.encode(*key))).expect("a 32-byte key fits Fernet"))
}

fn beside(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    name.into()
}

fn read(path: &Path) -> Result<Option<Document>, Failure> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(storage("read", &error)),
    };
    serde_json::from_slice(&bytes).map(Some).map_err(|error| {
        failure(
            "read",
            "secrets_file_malformed",
            FailureCategory::Persistence,
        )
        .with("line", error.line())
        .with("column", error.column())
    })
}

fn write(path: &Path, document: &Document) -> Result<(), Failure> {
    let text = serde_json::to_string_pretty(document)
        .expect("a document with text keys is valid JSON")
        .replace('\n', "\r\n");
    let temporary = beside(path, ".tmp");
    let written = File::create(&temporary)
        .and_then(|mut file| {
            file.write_all(text.as_bytes())?;
            file.sync_all()
        })
        .and_then(|()| fs::rename(&temporary, path));
    written.map_err(|error| {
        let _ = fs::remove_file(&temporary);
        storage("write", &error)
    })
}

fn storage(operation: &str, error: &io::Error) -> Failure {
    failure(
        operation,
        "secrets_file_unavailable",
        FailureCategory::Persistence,
    )
    .with("winerror", error.raw_os_error())
}

#[cfg(test)]
mod tests;
