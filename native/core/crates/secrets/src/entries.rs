use puripuly_base::{Failure, FailureCategory};

use crate::{Secret, failure, names};

pub(crate) trait Entries {
    fn get(&mut self, name: &str) -> Result<Option<Secret>, Failure>;
    fn set(&mut self, name: &str, value: &Secret) -> Result<(), Failure>;
    fn delete(&mut self, name: &str) -> Result<(), Failure>;
}

pub(crate) fn put(
    entries: &mut dyn Entries,
    name: &str,
    value: Option<&Secret>,
) -> Result<(), Failure> {
    match value {
        Some(value) => entries.set(name, value),
        None => entries.delete(name),
    }
}

pub(crate) fn filled(entries: &mut dyn Entries, name: &str) -> Result<Option<Secret>, Failure> {
    Ok(entries
        .get(name)?
        .filter(|value| !value.expose().is_empty()))
}

pub(crate) fn find(entries: &mut dyn Entries, name: &str) -> Result<Option<Secret>, Failure> {
    if let Some(value) = filled(entries, name)? {
        return Ok(Some(value));
    }
    let Some(earlier) = names::earlier(name) else {
        return Ok(None);
    };
    let value = filled(entries, earlier)?;
    if let Some(value) = &value
        && let Err(failure) = entries.set(name, value)
    {
        log::warn!("the secret stays under its earlier name: {failure}");
    }
    Ok(value)
}

pub(crate) fn unify_gemini(entries: &mut dyn Entries) -> Result<(), Failure> {
    let current = filled(entries, names::GEMINI)?;
    let transcribe = entries.get(names::GEMINI_TRANSCRIBE)?;
    let google = entries.get(names::GOOGLE)?;
    if current.is_none()
        && let Some(value) = transcribe
            .as_ref()
            .filter(|value| !value.expose().is_empty())
    {
        entries.set(names::GEMINI, value)?;
        if entries.get(names::GEMINI)?.as_ref() != Some(value) {
            return Err(failure(
                "unify_gemini",
                "secret_not_retained",
                FailureCategory::Persistence,
            ));
        }
    }
    for (name, value) in [
        (names::GEMINI_TRANSCRIBE, transcribe),
        (names::GOOGLE, google),
    ] {
        if value.is_some() {
            entries.delete(name)?;
        }
    }
    Ok(())
}

#[cfg(test)]
impl Entries for std::collections::BTreeMap<String, String> {
    fn get(&mut self, name: &str) -> Result<Option<Secret>, Failure> {
        Ok(std::collections::BTreeMap::get(self, name)
            .cloned()
            .map(Secret::from))
    }

    fn set(&mut self, name: &str, value: &Secret) -> Result<(), Failure> {
        self.insert(name.to_owned(), value.expose().to_owned());
        Ok(())
    }

    fn delete(&mut self, name: &str) -> Result<(), Failure> {
        self.remove(name);
        Ok(())
    }
}
