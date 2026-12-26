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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    type Stored = BTreeMap<String, String>;

    #[derive(Clone, Copy, Debug, PartialEq)]
    enum Trouble {
        Read(&'static str),
        Write,
        Readback,
        Forgotten,
        Delete(&'static str),
    }

    struct Troubled {
        stored: Stored,
        trouble: Trouble,
        written: bool,
    }

    impl Entries for Troubled {
        fn get(&mut self, name: &str) -> Result<Option<Secret>, Failure> {
            if matches!(self.trouble, Trouble::Read(refused) if refused == name)
                || self.trouble == Trouble::Readback && self.written
            {
                return Err(refused());
            }
            Entries::get(&mut self.stored, name)
        }

        fn set(&mut self, name: &str, value: &Secret) -> Result<(), Failure> {
            self.written = true;
            match self.trouble {
                Trouble::Write => Err(refused()),
                Trouble::Forgotten => Ok(()),
                _ => Entries::set(&mut self.stored, name, value),
            }
        }

        fn delete(&mut self, name: &str) -> Result<(), Failure> {
            if matches!(self.trouble, Trouble::Delete(refused) if refused == name) {
                return Err(refused());
            }
            Entries::delete(&mut self.stored, name)
        }
    }

    fn refused() -> Failure {
        failure("test", "refused", FailureCategory::Persistence)
    }

    fn stored(entries: &[(&str, &str)]) -> Stored {
        entries
            .iter()
            .map(|(name, value)| (name.to_string(), value.to_string()))
            .collect()
    }

    #[test]
    fn only_the_transcription_key_becomes_the_gemini_key() {
        let cases: [(&[_], Option<&str>); 7] = [
            (&[], None),
            (&[(names::GEMINI_TRANSCRIBE, "speech")], Some("speech")),
            (&[(names::GOOGLE, "retired")], None),
            (
                &[
                    (names::GEMINI_TRANSCRIBE, "speech"),
                    (names::GOOGLE, "retired"),
                ],
                Some("speech"),
            ),
            (
                &[
                    (names::GEMINI, "current"),
                    (names::GEMINI_TRANSCRIBE, "speech"),
                    (names::GOOGLE, "retired"),
                ],
                Some("current"),
            ),
            (
                &[(names::GEMINI, ""), (names::GEMINI_TRANSCRIBE, "speech")],
                Some("speech"),
            ),
            (
                &[(names::GEMINI_TRANSCRIBE, ""), (names::GOOGLE, "retired")],
                None,
            ),
        ];
        for (before, gemini) in cases {
            let mut entries = stored(before);
            entries.insert("unrelated".to_owned(), "kept".to_owned());
            let mut expected = stored(&[("unrelated", "kept")]);
            expected.extend(gemini.map(|key| (names::GEMINI.to_owned(), key.to_owned())));
            for _ in 0..2 {
                unify_gemini(&mut entries).unwrap();
                assert_eq!(entries, expected, "{before:?}");
            }
        }
    }

    #[test]
    fn an_old_key_is_deleted_only_once_the_new_one_is_safe() {
        let before = stored(&[
            (names::GEMINI_TRANSCRIBE, "speech"),
            (names::GOOGLE, "retired"),
        ]);
        let mut copied = before.clone();
        copied.insert(names::GEMINI.to_owned(), "speech".to_owned());
        let mut half = copied.clone();
        half.remove(names::GEMINI_TRANSCRIBE);
        for (trouble, code, left) in [
            (Trouble::Read(names::GEMINI), "refused", &before),
            (Trouble::Read(names::GEMINI_TRANSCRIBE), "refused", &before),
            (Trouble::Read(names::GOOGLE), "refused", &before),
            (Trouble::Write, "refused", &before),
            (Trouble::Forgotten, "secret_not_retained", &before),
            (Trouble::Readback, "refused", &copied),
            (
                Trouble::Delete(names::GEMINI_TRANSCRIBE),
                "refused",
                &copied,
            ),
            (Trouble::Delete(names::GOOGLE), "refused", &half),
        ] {
            let mut entries = Troubled {
                stored: before.clone(),
                trouble,
                written: false,
            };
            let failed = unify_gemini(&mut entries).unwrap_err();
            assert_eq!(failed.code, code, "{trouble:?}");
            assert_eq!(&entries.stored, left, "{trouble:?}");
            unify_gemini(&mut entries.stored).unwrap();
            let expected = stored(&[(names::GEMINI, "speech")]);
            assert_eq!(entries.stored, expected, "{trouble:?}");
        }
    }
}
