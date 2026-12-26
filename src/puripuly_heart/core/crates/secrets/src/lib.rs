mod credentials;
mod encrypted_file;
mod entries;
mod identity;
pub mod names;
mod secret;
mod store;

pub use identity::rotation::{Rotation, RotationRequest};
pub use identity::{IdentityState, ManagedIdentity, Proof, SavedIdentity};
pub use secret::Secret;
pub use store::{Backend, Presence, Previous, SecretStore};

use puripuly_base::{Failure, FailureCategory};

fn failure(operation: &str, code: &str, category: FailureCategory) -> Failure {
    Failure::new("secret_store", operation, code, category)
}
