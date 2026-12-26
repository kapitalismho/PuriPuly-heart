use puripuly_secrets::Secret;
use puripuly_settings::ManagedConnection;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::Source;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Binding {
    credential_digest: String,
    pub delivery_id: String,
    pub installation_id: String,
    pub managed_credential_ref: String,
    pub operation_id: String,
    source: String,
}

impl Binding {
    pub fn new(
        source: Source,
        installation_id: &str,
        operation_id: &str,
        delivery_id: &str,
        reference: &str,
        key: &Secret,
    ) -> Self {
        Self {
            credential_digest: digest(key),
            delivery_id: delivery_id.to_owned(),
            installation_id: installation_id.to_owned(),
            managed_credential_ref: reference.to_owned(),
            operation_id: operation_id.to_owned(),
            source: source.as_str().to_owned(),
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        let binding: Self = serde_json::from_str(text).ok()?;
        let filled = [
            &binding.credential_digest,
            &binding.delivery_id,
            &binding.installation_id,
            &binding.managed_credential_ref,
            &binding.operation_id,
        ]
        .iter()
        .all(|text| !text.is_empty());
        (filled && Source::parse(&binding.source).is_some()).then_some(binding)
    }

    pub fn text(&self) -> String {
        serde_json::to_string(self).expect("a binding is plain text")
    }

    pub fn holds(&self, source: Source, installation_id: &str, key: &Secret) -> bool {
        self.source == source.as_str()
            && self.installation_id == installation_id
            && self.credential_digest == digest(key)
    }

    pub fn proves(&self, source: Source, saved: &ManagedConnection, key: &Secret) -> bool {
        !is_pending(source, saved)
            && self.holds(source, &saved.installation_id, key)
            && saved.active_managed_credential_ref.as_ref() == Some(&self.managed_credential_ref)
    }
}

fn is_pending(source: Source, saved: &ManagedConnection) -> bool {
    let elsewhere =
        saved.pending_managed_operation_source.as_deref() == Some(source.other().as_str());
    saved.pending_delivery_ack_source.as_deref() == Some(source.as_str())
        || saved.pending_managed_operation_id.is_some() && !elsewhere
}

fn digest(key: &Secret) -> String {
    let digest = Sha256::digest(key.expose().trim());
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    const KEY: &str = "sk-managed";

    fn text(change: impl FnOnce(&mut Value)) -> String {
        let mut binding = json!({
            "source": "discord", "installation_id": "here", "operation_id": "op",
            "delivery_id": "delivery", "managed_credential_ref": "ref",
            "credential_digest": digest(&Secret::from(KEY.to_owned())),
        });
        change(&mut binding);
        binding.to_string()
    }

    #[test]
    fn a_key_works_only_with_the_binding_it_came_with() {
        let settled = ManagedConnection {
            installation_id: "here".to_owned(),
            active_managed_credential_ref: Some("ref".to_owned()),
            ..ManagedConnection::default()
        };
        let fits = |saved: &ManagedConnection, text: &str| {
            let key = Secret::from(KEY.to_owned());
            Binding::parse(text).is_some_and(|binding| binding.proves(Source::Discord, saved, &key))
        };
        let good = text(|_| {});
        assert!(fits(&settled, &good));
        assert!(!fits(&settled, ""));
        for (field, wrong) in [
            ("source", json!("qq")),
            ("source", json!("elsewhere")),
            ("installation_id", json!("elsewhere")),
            ("managed_credential_ref", json!("older")),
            ("credential_digest", json!("another key")),
            ("operation_id", json!("")),
            ("delivery_id", Value::Null),
            ("unknown", json!("field")),
        ] {
            let wrong = text(|binding| binding[field] = wrong);
            assert!(!fits(&settled, &wrong), "{wrong}");
        }
        let operation = |source: Option<&str>| ManagedConnection {
            pending_managed_operation_id: Some("op".to_owned()),
            pending_managed_operation_source: source.map(str::to_owned),
            ..settled.clone()
        };
        for unsettled in [
            operation(None),
            operation(Some("discord")),
            ManagedConnection {
                active_managed_credential_ref: None,
                ..settled.clone()
            },
            ManagedConnection {
                pending_delivery_ack_source: Some("discord".to_owned()),
                ..settled.clone()
            },
        ] {
            assert!(!fits(&unsettled, &good));
        }
        assert!(fits(&operation(Some("qq")), &good));
    }
}
