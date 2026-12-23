mod annotation;
mod chinese;
mod convert;
mod dictionary;
mod japanese;
mod korean;
mod resolution;
mod service;

pub use annotation::{Annotation, Language, Reading, Span};
pub use dictionary::{
    DICTIONARY_BYTES, DICTIONARY_ID, DICTIONARY_NAME, DictionaryState, DictionaryStatus,
};
pub use resolution::LanguageRun;
pub use service::{Answer, Languages, ReadingsHandle};

#[cfg(test)]
mod tests;
