use puripuly_base::Failure;
use puripuly_secrets::{Secret, SecretStore};
use puripuly_settings::ManagedConnection;

use crate::Source;
use crate::binding::Binding;
use crate::saved::{binding_name, key_name};

#[derive(Clone, Debug)]
pub enum HeldKey {
    Usable(Secret),
    Missing,
    Conflict,
    Unreadable(Failure),
}

pub async fn held_key(
    source: Source,
    connection: &ManagedConnection,
    secrets: &SecretStore,
) -> HeldKey {
    let get = async |name: &'static str| {
        let found = secrets.get(name).await;
        found.map_err(|failure| failure.with("secret_key", name))
    };
    let looked = async {
        let other = get(key_name(source.other())).await?;
        if other.is_some_and(|key| !key.is_blank()) {
            return Ok(HeldKey::Conflict);
        }
        let Some(key) = get(key_name(source)).await?.filter(|key| !key.is_blank()) else {
            return Ok(HeldKey::Missing);
        };
        let proved = get(binding_name(source)).await?.is_none_or(|text| {
            Binding::parse(text.expose())
                .is_some_and(|binding| binding.proves(source, connection, &key))
        });
        Ok(if proved {
            HeldKey::Usable(key)
        } else {
            HeldKey::Missing
        })
    };
    looked.await.unwrap_or_else(HeldKey::Unreadable)
}
