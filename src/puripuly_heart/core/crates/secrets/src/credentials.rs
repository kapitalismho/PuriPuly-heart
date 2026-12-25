use std::{ffi::c_void, slice};

use puripuly_base::{Failure, FailureCategory};
use sha2::{Digest, Sha256};
use windows::{
    Win32::{
        Foundation::{
            CloseHandle, ERROR_NOT_FOUND, HANDLE, WAIT_ABANDONED, WAIT_OBJECT_0, WIN32_ERROR,
        },
        Security::{
            Credentials::{
                CRED_PERSIST_ENTERPRISE, CRED_TYPE_GENERIC, CREDENTIALW, CredDeleteW, CredFree,
                CredReadW, CredWriteW,
            },
            GetLengthSid, GetTokenInformation, TOKEN_QUERY, TOKEN_USER, TokenUser,
        },
        System::Threading::{
            CreateMutexW, GetCurrentProcess, INFINITE, OpenProcessToken, ReleaseMutex,
            WaitForSingleObject,
        },
    },
    core::{Error, HSTRING, PWSTR, w},
};
use zeroize::{Zeroize, Zeroizing};

use crate::{Secret, entries::Entries, failure};

pub(crate) struct CredentialManager {
    service: String,
    vault_mutex: HSTRING,
    identity_mutex: HSTRING,
}

pub(crate) struct ServiceLock(HANDLE);

pub(crate) struct LockedCredentials<'a> {
    service: &'a str,
    _lock: ServiceLock,
}

struct Credential {
    user: Option<String>,
    blob: Zeroizing<Vec<u8>>,
}

impl CredentialManager {
    pub(crate) fn open(service: &str) -> Result<Self, Failure> {
        let account = account().map_err(|error| unavailable(&error))?;
        let mutex = |group| HSTRING::from(mutex_name(group, &account, service));
        Ok(Self {
            service: service.to_owned(),
            vault_mutex: mutex("vault"),
            identity_mutex: mutex("identity"),
        })
    }

    pub(crate) fn lock(&self) -> Result<LockedCredentials<'_>, Failure> {
        Ok(LockedCredentials {
            service: &self.service,
            _lock: ServiceLock::acquire(&self.vault_mutex)?,
        })
    }

    pub(crate) fn lock_identity(&self) -> Result<ServiceLock, Failure> {
        ServiceLock::acquire(&self.identity_mutex)
    }
}

fn mutex_name(group: &str, account: &[u8], service: &str) -> String {
    let mut hash = Sha256::new();
    hash.update(account);
    hash.update([0]);
    hash.update(service.to_lowercase());
    let namespace: String = hash
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    format!("Global\\puripuly-heart-credentials-{group}-{namespace}")
}

impl ServiceLock {
    fn acquire(name: &HSTRING) -> Result<Self, Failure> {
        let handle =
            unsafe { CreateMutexW(None, false, name) }.map_err(|error| unavailable(&error))?;
        let waited = unsafe { WaitForSingleObject(handle, INFINITE) };
        if waited == WAIT_OBJECT_0 || waited == WAIT_ABANDONED {
            return Ok(Self(handle));
        }
        let error = Error::from_thread();
        let _ = unsafe { CloseHandle(handle) };
        Err(unavailable(&error))
    }
}

impl Drop for ServiceLock {
    fn drop(&mut self) {
        unsafe {
            let _ = ReleaseMutex(self.0);
            let _ = CloseHandle(self.0);
        }
    }
}

impl LockedCredentials<'_> {
    fn moved(&self, user: &str) -> String {
        format!("{user}@{}", self.service)
    }
}

impl Entries for LockedCredentials<'_> {
    fn get(&mut self, name: &str) -> Result<Option<Secret>, Failure> {
        let found = match read(self.service)? {
            Some(last) if last.user.as_deref() == Some(name) => Some(last),
            _ => read(&self.moved(name))?,
        };
        found.map(|credential| credential.value()).transpose()
    }

    fn set(&mut self, name: &str, value: &Secret) -> Result<(), Failure> {
        if let Some(last) = read(self.service)? {
            let target = self.moved(last.user.as_deref().unwrap_or("None"));
            write(&target, last.user.as_deref(), &last.value()?)?;
        }
        write(self.service, Some(name), value)
    }

    fn delete(&mut self, name: &str) -> Result<(), Failure> {
        let moved = self.moved(name);
        let mut deleted = false;
        let mut foreign = false;
        for target in [self.service, &moved] {
            match read(target)? {
                Some(credential) if credential.user.as_deref() == Some(name) => {
                    remove(target)?;
                    deleted = true;
                }
                Some(_) => foreign = target == moved,
                None => {}
            }
        }
        if foreign && !deleted {
            return Err(failure(
                "delete",
                "secret_name_taken",
                FailureCategory::Persistence,
            ));
        }
        Ok(())
    }
}

impl Credential {
    fn value(&self) -> Result<Secret, Failure> {
        decode(&self.blob)
            .ok_or_else(|| failure("get", "secret_undecodable", FailureCategory::Persistence))
    }
}

fn decode(blob: &[u8]) -> Option<Secret> {
    let (units, big_endian) = match blob {
        [0xFF, 0xFE, rest @ ..] => (rest, false),
        [0xFE, 0xFF, rest @ ..] => (rest, true),
        _ => (blob, false),
    };
    let unit = if big_endian {
        u16::from_be_bytes
    } else {
        u16::from_le_bytes
    };
    let mut text = Zeroizing::new(String::with_capacity(units.len() / 2 * 3));
    let (pairs, odd) = units.as_chunks::<2>();
    let wide = odd.is_empty()
        && char::decode_utf16(pairs.iter().map(|pair| unit(*pair)))
            .all(|character| character.map(|character| text.push(character)).is_ok());
    if wide {
        return Some(Secret::from(std::mem::take(&mut *text)));
    }
    std::str::from_utf8(blob)
        .ok()
        .map(|text| Secret::from(text.to_owned()))
}

fn read(target: &str) -> Result<Option<Credential>, Failure> {
    let mut found: *mut CREDENTIALW = std::ptr::null_mut();
    match unsafe { CredReadW(&HSTRING::from(target), CRED_TYPE_GENERIC, None, &mut found) } {
        Ok(()) => {}
        Err(error) if is_missing(&error) => return Ok(None),
        Err(error) => return Err(refused("get", "secret_unreadable", &error)),
    }
    unsafe {
        let credential = &*found;
        let user = (!credential.UserName.is_null())
            .then(|| String::from_utf16_lossy(credential.UserName.as_wide()));
        let mut blob = Zeroizing::new(Vec::new());
        if credential.CredentialBlobSize > 0 {
            let bytes = slice::from_raw_parts_mut(
                credential.CredentialBlob,
                credential.CredentialBlobSize as usize,
            );
            blob.extend_from_slice(bytes);
            bytes.zeroize();
        }
        CredFree(found as *const c_void);
        Ok(Some(Credential { user, blob }))
    }
}

fn write(target: &str, user: Option<&str>, value: &Secret) -> Result<(), Failure> {
    let target = HSTRING::from(target);
    let user = user.map(HSTRING::from);
    let mut blob = Zeroizing::new(Vec::with_capacity(value.expose().len()));
    blob.extend(value.expose().encode_utf16());
    let bytes = blob.len() * 2;
    let credential = CREDENTIALW {
        Type: CRED_TYPE_GENERIC,
        TargetName: PWSTR(target.as_ptr().cast_mut()),
        Comment: PWSTR(w!("Stored using python-keyring").as_ptr().cast_mut()),
        CredentialBlobSize: bytes as u32,
        CredentialBlob: blob.as_mut_ptr().cast(),
        Persist: CRED_PERSIST_ENTERPRISE,
        UserName: user
            .as_ref()
            .map_or(PWSTR::null(), |user| PWSTR(user.as_ptr().cast_mut())),
        ..Default::default()
    };
    unsafe { CredWriteW(&credential, 0) }
        .map_err(|error| refused("set", "secret_write_failed", &error).with("bytes", bytes))
}

fn remove(target: &str) -> Result<(), Failure> {
    match unsafe { CredDeleteW(&HSTRING::from(target), CRED_TYPE_GENERIC, None) } {
        Err(error) if !is_missing(&error) => Err(refused("delete", "secret_delete_failed", &error)),
        _ => Ok(()),
    }
}

fn account() -> Result<Vec<u8>, Error> {
    unsafe {
        let mut token = HANDLE::default();
        OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token)?;
        let mut size = 0;
        let _ = GetTokenInformation(token, TokenUser, None, 0, &mut size);
        let mut user = vec![0_u64; (size as usize).div_ceil(8)];
        let read = GetTokenInformation(
            token,
            TokenUser,
            Some(user.as_mut_ptr().cast()),
            size,
            &mut size,
        );
        let _ = CloseHandle(token);
        read?;
        let sid = (*user.as_ptr().cast::<TOKEN_USER>()).User.Sid;
        Ok(slice::from_raw_parts(sid.0.cast::<u8>(), GetLengthSid(sid) as usize).to_vec())
    }
}

fn is_missing(error: &Error) -> bool {
    error.code() == ERROR_NOT_FOUND.to_hresult()
}

fn refused(operation: &str, code: &str, error: &Error) -> Failure {
    let number = WIN32_ERROR::from_error(error).map_or(error.code().0 as u32, |error| error.0);
    failure(operation, code, FailureCategory::Persistence).with("winerror", number)
}

fn unavailable(error: &Error) -> Failure {
    refused("lock", "secret_store_unavailable", error)
}

#[cfg(test)]
mod tests;
