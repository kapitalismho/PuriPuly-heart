use std::collections::BTreeMap;
use std::fmt::Write;

use puripuly_base::{Failure, FailureCategory};
use puripuly_gemma::{Model, Selection};
use puripuly_secrets::{Secret, SecretStore, names};
use puripuly_settings::{
    CheckOutcome, Connection, EndpointMode, Evidence, OPENAI_GPT_6_LUNA, QwenRegion, Settings,
    Translation, TranslationModel, VerifiedProvider,
};
use puripuly_translation::alibaba::{self, Region};
use puripuly_translation::extension::Extensions;
use puripuly_translation::{
    CompatibleServer, KeyCheck, OpenRouterKey, OpenRouterModel, Secret as ServiceKey, ServiceConfig,
};
use puripuly_view::ManagedKey;
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};

const LONGEST_USER: usize = 256;
const BINDING_FIELDS: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Account {
    Discord,
    Qq,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Unusable {
    NotReady,
    Unreadable(Failure),
}

impl From<Failure> for Unusable {
    fn from(failure: Failure) -> Self {
        Self::Unreadable(failure)
    }
}

impl Account {
    fn key(self) -> &'static str {
        match self {
            Self::Discord => names::OPENROUTER_MANAGED,
            Self::Qq => names::OPENROUTER_MANAGED_QQ,
        }
    }

    fn binding(self) -> &'static str {
        match self {
            Self::Discord => names::OPENROUTER_MANAGED_BINDING,
            Self::Qq => names::OPENROUTER_MANAGED_QQ_BINDING,
        }
    }

    fn other(self) -> Self {
        match self {
            Self::Discord => Self::Qq,
            Self::Qq => Self::Discord,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Discord => "discord",
            Self::Qq => "qq",
        }
    }

    pub fn of(connection: &Connection) -> Option<Self> {
        match connection {
            Connection::Managed => Some(Self::Discord),
            Connection::ManagedChina => Some(Self::Qq),
            _ => None,
        }
    }
}

pub(crate) fn same_service(before: &Settings, after: &Settings) -> bool {
    let (old, new) = (&before.intent.translation, &after.intent.translation);
    if (&old.model, &old.connection) != (&new.model, &new.connection) {
        return false;
    }
    let same_details = match new.model {
        TranslationModel::DeepseekV4Flash41 => old.deepseek == new.deepseek,
        TranslationModel::Qwen38Flash => {
            let region = new.qwen.region;
            old.qwen.region == region
                && old.qwen.llm_model == new.qwen.llm_model
                && old.qwen.endpoint(region) == new.qwen.endpoint(region)
        }
        TranslationModel::LocalLlm => before.intent.local_llm == after.intent.local_llm,
        TranslationModel::ManagedGemma | TranslationModel::ManagedGemma26b => {
            old.gpu_device_id == new.gpu_device_id
        }
        TranslationModel::CustomHttp => old.http_extension_id == new.http_extension_id,
        _ => true,
    };
    let managed = Account::of(&new.connection).is_some();
    same_details && (!managed || before.state.managed_connection == after.state.managed_connection)
}

fn own_key(translation: &Translation) -> Option<&'static str> {
    match (&translation.model, &translation.connection) {
        (_, connection) if Account::of(connection).is_some() => None,
        (TranslationModel::DeepseekV4Flash41, Connection::OfficialByok) => Some(names::DEEPSEEK),
        (TranslationModel::Gemma4 | TranslationModel::DeepseekV4Flash41, _)
        | (TranslationModel::Gpt6Luna, Connection::Openrouter) => Some(names::OPENROUTER),
        (TranslationModel::Gpt6Luna, Connection::OfficialByok) => Some(names::OPENAI),
        (TranslationModel::Qwen38Flash, _) => Some(qwen_key(translation.qwen.region)),
        (TranslationModel::LocalLlm, _) => Some(names::LOCAL_LLM),
        _ => None,
    }
}

pub(crate) fn uses_key(settings: &Settings, extensions: &Extensions, name: &str) -> bool {
    let translation = &settings.intent.translation;
    if translation.model != TranslationModel::CustomHttp {
        return own_key(translation) == Some(name);
    }
    let chosen = translation.http_extension_id.as_deref();
    chosen
        .and_then(|id| extensions.get(id))
        .is_some_and(|extension| extension.secret_keys().any(|(_, known)| known == name))
}

pub(crate) async fn resolve(
    settings: &Settings,
    secrets: &SecretStore,
    extensions: &Extensions,
) -> Result<ServiceConfig, Unusable> {
    let translation = &settings.intent.translation;
    let account = Account::of(&translation.connection);
    match (&translation.model, &translation.connection) {
        (TranslationModel::IndexTranslate35b, _) => Ok(ServiceConfig::IndexTranslate),
        (TranslationModel::ManagedGemma, Connection::Gpu) => Ok(ServiceConfig::Gemma(
            Selection::gpu(Model::E4b, &translation.gpu_device_id),
        )),
        (TranslationModel::ManagedGemma, _) => Ok(ServiceConfig::Gemma(Selection::cpu())),
        (TranslationModel::ManagedGemma26b, _) => Ok(ServiceConfig::Gemma(Selection::gpu(
            Model::Moe26b,
            &translation.gpu_device_id,
        ))),
        (TranslationModel::Gemma4, Connection::Managed) => {
            managed(settings, secrets, Account::Discord, OpenRouterModel::Gemma).await
        }
        (TranslationModel::Gemma4, Connection::OpenrouterKorea) => {
            own_openrouter(translation, secrets, OpenRouterModel::GemmaKorea).await
        }
        (TranslationModel::Gemma4, _) => {
            own_openrouter(translation, secrets, OpenRouterModel::Gemma).await
        }
        (TranslationModel::DeepseekV4Flash41, Connection::OfficialByok) => {
            Ok(ServiceConfig::DeepSeek {
                api_key: own(translation, secrets).await?,
                model: translation.deepseek.llm_model.clone(),
            })
        }
        (TranslationModel::DeepseekV4Flash41, _) => match account {
            Some(account) => managed(settings, secrets, account, OpenRouterModel::DeepSeek).await,
            None => own_openrouter(translation, secrets, OpenRouterModel::DeepSeek).await,
        },
        (TranslationModel::Gpt6Luna, Connection::Openrouter) => {
            own_openrouter(translation, secrets, OpenRouterModel::Gpt6Luna).await
        }
        (TranslationModel::Gpt6Luna, Connection::OfficialByok) => Ok(ServiceConfig::OpenAi {
            api_key: own(translation, secrets).await?,
        }),
        (TranslationModel::Qwen38Flash, _) => {
            let region = translation.qwen.region;
            Ok(ServiceConfig::Qwen {
                api_key: own(translation, secrets).await?,
                model: translation.qwen.llm_model.clone(),
                base_url: qwen_base_url(settings, region).ok_or(Unusable::NotReady)?,
            })
        }
        (TranslationModel::LocalLlm, _) => {
            let local = &settings.intent.local_llm;
            let api_key = secrets.usable(names::LOCAL_LLM).await?;
            CompatibleServer::new(
                &local.base_url,
                &local.model,
                api_key.as_ref().map(Secret::expose),
                local.extra_body.clone(),
            )
            .map(ServiceConfig::Compatible)
            .map_err(|_| Unusable::NotReady)
        }
        (TranslationModel::CustomHttp, _) => {
            let extension = translation
                .http_extension_id
                .as_deref()
                .and_then(|id| extensions.get(id))
                .ok_or(Unusable::NotReady)?
                .clone();
            let mut values = BTreeMap::new();
            for (secret, name) in extension.secret_keys() {
                values.insert(secret.id.clone(), key(secrets, &name).await?);
            }
            Ok(ServiceConfig::Extension {
                extension,
                secrets: values,
            })
        }
        _ => Err(Unusable::NotReady),
    }
}

async fn key(secrets: &SecretStore, name: &str) -> Result<ServiceKey, Unusable> {
    match secrets.usable(name).await? {
        Some(value) if !value.is_blank() => Ok(ServiceKey::new(value.expose().trim())),
        _ => Err(Unusable::NotReady),
    }
}

async fn own(translation: &Translation, secrets: &SecretStore) -> Result<ServiceKey, Unusable> {
    key(secrets, own_key(translation).ok_or(Unusable::NotReady)?).await
}

async fn own_openrouter(
    translation: &Translation,
    secrets: &SecretStore,
    model: OpenRouterModel,
) -> Result<ServiceConfig, Unusable> {
    let key = OpenRouterKey::Own(own(translation, secrets).await?);
    Ok(ServiceConfig::OpenRouter { key, model })
}

async fn managed(
    settings: &Settings,
    secrets: &SecretStore,
    account: Account,
    model: OpenRouterModel,
) -> Result<ServiceConfig, Unusable> {
    if managed_key(settings, secrets, account).await != ManagedKey::Ready {
        return Err(Unusable::NotReady);
    }
    let key = key(secrets, account.key()).await?;
    let user = managed_user(settings, secrets).await;
    Ok(ServiceConfig::OpenRouter {
        key: OpenRouterKey::Managed { key, user },
        model,
    })
}

pub(crate) async fn managed_key(
    settings: &Settings,
    secrets: &SecretStore,
    account: Account,
) -> ManagedKey {
    let read = async {
        if present(secrets, account.other().key()).await?.is_some() {
            return Ok(ManagedKey::Conflict);
        }
        let Some(key) = present(secrets, account.key()).await? else {
            return Ok(ManagedKey::Missing);
        };
        let bound = match secrets.get(account.binding()).await? {
            Some(binding) => is_bound(settings, account, &key, &binding),
            None => true,
        };
        Ok::<_, Failure>(if bound {
            ManagedKey::Ready
        } else {
            ManagedKey::Missing
        })
    };
    read.await.unwrap_or(ManagedKey::Unreadable)
}

async fn present(secrets: &SecretStore, name: &str) -> Result<Option<Secret>, Failure> {
    Ok(secrets.get(name).await?.filter(|value| !value.is_blank()))
}

fn is_bound(settings: &Settings, account: Account, key: &Secret, binding: &Secret) -> bool {
    let Ok(binding) = serde_json::from_str::<Map<String, Value>>(binding.expose()) else {
        return false;
    };
    let connection = &settings.state.managed_connection;
    let source = account.as_str();
    let is =
        |field: &str, expected: &str| binding.get(field).and_then(Value::as_str) == Some(expected);
    let given = |value: &Value| value.as_str().is_some_and(|value| !value.is_empty());
    let pending = connection
        .pending_managed_operation_id
        .as_deref()
        .is_some_and(|id| !id.is_empty())
        && connection
            .pending_managed_operation_source
            .as_deref()
            .is_none_or(|by| by == source)
        || connection.pending_delivery_ack_source.as_deref() == Some(source);
    let reference = connection
        .active_managed_credential_ref
        .as_deref()
        .is_some_and(|active| is("managed_credential_ref", active));
    !pending
        && reference
        && is("source", source)
        && is("installation_id", &connection.installation_id)
        && binding.len() == BINDING_FIELDS
        && binding.contains_key("operation_id")
        && binding.contains_key("delivery_id")
        && binding.values().all(given)
        && is("credential_digest", &digest(key.expose().trim()))
}

async fn managed_user(settings: &Settings, secrets: &SecretStore) -> Option<String> {
    let installation = settings.state.managed_connection.installation_id.trim();
    let read = |name| async move {
        let value = present(secrets, name).await.ok()??;
        Some(value.expose().trim().to_owned())
    };
    let user = read(names::OPENROUTER_MANAGED_USER).await?;
    let known = read(names::OPENROUTER_MANAGED_USER_INSTALLATION).await?;
    (!installation.is_empty() && known == installation && user.chars().count() <= LONGEST_USER)
        .then_some(user)
}

fn region(region: QwenRegion) -> Region {
    match region {
        QwenRegion::Beijing => Region::Beijing,
        QwenRegion::Singapore => Region::Singapore,
    }
}

pub(crate) fn qwen_key(region: QwenRegion) -> &'static str {
    match region {
        QwenRegion::Beijing => names::ALIBABA_BEIJING,
        QwenRegion::Singapore => names::ALIBABA_SINGAPORE,
    }
}

fn qwen_base_url(settings: &Settings, of: QwenRegion) -> Option<String> {
    let endpoint = settings.intent.translation.qwen.endpoint(of);
    match endpoint.endpoint_mode {
        EndpointMode::LegacyShared => Some(alibaba::shared_base_url(region(of))),
        EndpointMode::WorkspaceDedicated => {
            alibaba::workspace_base_url(region(of), &endpoint.api_host).ok()
        }
    }
}

pub(crate) fn qwen_region(provider: VerifiedProvider) -> Option<QwenRegion> {
    match provider {
        VerifiedProvider::AlibabaBeijing => Some(QwenRegion::Beijing),
        VerifiedProvider::AlibabaSingapore => Some(QwenRegion::Singapore),
        _ => None,
    }
}

pub(crate) fn key_check(
    settings: &Settings,
    provider: VerifiedProvider,
) -> Option<crate::runtime::KeyCheck> {
    use crate::runtime::KeyCheck::Recognition;
    use puripuly_services::KeyCheck as Service;
    let check = match provider {
        VerifiedProvider::Openrouter => KeyCheck::OpenRouter,
        VerifiedProvider::Openai => KeyCheck::OpenAi,
        VerifiedProvider::Deepseek => KeyCheck::DeepSeek,
        VerifiedProvider::AlibabaBeijing | VerifiedProvider::AlibabaSingapore => KeyCheck::Qwen {
            base_url: qwen_base_url(settings, qwen_region(provider)?)?,
            model: settings.intent.translation.qwen.llm_model.clone(),
        },
        VerifiedProvider::Deepgram => return Some(Recognition(Service::Deepgram)),
        VerifiedProvider::Gemini => return Some(Recognition(Service::Gemini)),
        VerifiedProvider::ElevenlabsScribe => return Some(Recognition(Service::Scribe)),
        VerifiedProvider::Soniox => return Some(Recognition(Service::Soniox)),
    };
    Some(crate::runtime::KeyCheck::Translation(check))
}

pub(crate) fn proof(
    settings: &Settings,
    provider: VerifiedProvider,
    name: &str,
    key: &Secret,
) -> Evidence {
    let mut context = Map::new();
    context.insert("flow".to_owned(), "settings_api_key_verification".into());
    if provider == VerifiedProvider::Openai {
        context.insert("model".to_owned(), OPENAI_GPT_6_LUNA.into());
    }
    if let Some(of) = qwen_region(provider) {
        let endpoint = settings.intent.translation.qwen.endpoint(of);
        let base_url = qwen_base_url(settings, of).unwrap_or_default();
        let host = base_url
            .strip_prefix("https://")
            .and_then(|rest| rest.split('/').next())
            .unwrap_or_default();
        let Value::Object(connection) = json!({
            "base_url": format!("https://{host}/api/v1"),
            "region": of.as_str(),
            "endpoint_mode": endpoint.endpoint_mode.as_str(),
            "host": host,
            "capability": "translation",
            "revision": endpoint.revision,
            "model": settings.intent.translation.qwen.llm_model,
            "low_latency": settings.intent.stt.low_latency_mode,
        }) else {
            unreachable!("a literal object")
        };
        context.extend(connection);
    }
    Evidence {
        outcome: CheckOutcome::Verified,
        provider: provider.as_str().to_owned(),
        secret_key: name.to_owned(),
        secret_revision: None,
        secret_fingerprint: Some(format!("sha256:{}", digest(key.expose()))),
        verifier_context: context,
        verifier_evidence: Map::from_iter([("source".to_owned(), "provider_verifier".into())]),
    }
}

pub(crate) fn digest(text: &str) -> String {
    let mut digest = String::with_capacity(64);
    for byte in Sha256::digest(text.as_bytes()) {
        let _ = write!(digest, "{byte:02x}");
    }
    digest
}

pub(crate) fn untranslatable() -> Failure {
    Failure::new(
        "translation",
        "activate",
        "translation_unavailable",
        FailureCategory::Configuration,
    )
}

#[cfg(test)]
mod tests {
    use puripuly_secrets::Backend;

    use super::*;

    const KEY: &str = "sk-managed";

    fn settings(connection: Connection) -> Settings {
        let mut settings = Settings::default();
        settings.intent.translation.model = TranslationModel::Gemma4;
        settings.intent.translation.connection = connection;
        let managed = &mut settings.state.managed_connection;
        managed.installation_id = "here".to_owned();
        managed.active_managed_credential_ref = Some("ref".to_owned());
        settings
    }

    fn receipt(change: impl FnOnce(&mut Value)) -> String {
        let mut receipt = json!({
            "source": "discord", "installation_id": "here", "operation_id": "op",
            "delivery_id": "delivery", "managed_credential_ref": "ref",
            "credential_digest": digest(KEY),
        });
        change(&mut receipt);
        receipt.to_string()
    }

    async fn store(folder: &tempfile::TempDir, held: &[(&str, &str)]) -> SecretStore {
        let secrets = SecretStore::with_backend(Backend::EncryptedFile {
            path: folder.path().join("secrets.json"),
            passphrase: Secret::from("trial".to_owned()),
        });
        for (name, value) in held {
            secrets
                .set(name, Secret::from((*value).to_owned()))
                .await
                .unwrap();
        }
        secrets
    }

    async fn resolved(settings: &Settings, held: &[(&str, &str)]) -> Option<ServiceConfig> {
        let folder = tempfile::tempdir().unwrap();
        let secrets = store(&folder, held).await;
        resolve(settings, &secrets, &Extensions::default())
            .await
            .ok()
    }

    fn uses(user: Option<&str>) -> Option<ServiceConfig> {
        let key = ServiceKey::new(KEY);
        let key = OpenRouterKey::Managed {
            key,
            user: user.map(str::to_owned),
        };
        Some(ServiceConfig::OpenRouter {
            key,
            model: OpenRouterModel::Gemma,
        })
    }

    #[test]
    fn an_issued_key_works_only_with_the_receipt_it_came_with() {
        let discord = settings(Connection::Managed);
        let fits = |settings: &Settings, receipt: String| {
            let key = Secret::from(KEY.to_owned());
            is_bound(settings, Account::Discord, &key, &Secret::from(receipt))
        };
        let good = receipt(|_| {});
        assert!(fits(&discord, good.clone()));
        assert!(!fits(&discord, String::new()));
        for (field, wrong) in [
            ("source", json!("qq")),
            ("installation_id", json!("elsewhere")),
            ("managed_credential_ref", json!("older")),
            ("credential_digest", json!(digest("another key"))),
            ("operation_id", json!("")),
            ("delivery_id", Value::Null),
            ("unknown", json!("field")),
        ] {
            assert!(
                !fits(&discord, receipt(|receipt| receipt[field] = wrong)),
                "{field}"
            );
        }

        let changed = |change: fn(&mut puripuly_settings::ManagedConnection)| {
            let mut settings = discord.clone();
            change(&mut settings.state.managed_connection);
            settings
        };
        for unsettled in [
            changed(|managed| managed.active_managed_credential_ref = None),
            changed(|managed| managed.pending_delivery_ack_source = Some("discord".to_owned())),
            changed(|managed| managed.pending_managed_operation_id = Some("op".to_owned())),
        ] {
            assert!(!fits(&unsettled, good.clone()));
        }
        let elsewhere = changed(|managed| {
            managed.pending_managed_operation_id = Some("op".to_owned());
            managed.pending_managed_operation_source = Some("qq".to_owned());
        });
        assert!(fits(&elsewhere, good));
    }

    #[tokio::test]
    async fn two_issued_keys_are_a_conflict_and_the_users_own_key_is_not_an_issued_one() {
        let folder = tempfile::tempdir().unwrap();
        let both = [
            (names::OPENROUTER_MANAGED, KEY),
            (names::OPENROUTER_MANAGED_QQ, "other"),
        ];
        let secrets = store(&folder, &both).await;
        for account in [Account::Discord, Account::Qq] {
            let found = managed_key(&settings(Connection::Managed), &secrets, account).await;
            assert_eq!(found, ManagedKey::Conflict);
        }
        assert_eq!(resolved(&settings(Connection::Managed), &both).await, None);
        assert_eq!(
            resolved(&settings(Connection::Openrouter), &both).await,
            None
        );
        let own = [(names::OPENROUTER, "sk-own")];
        assert_eq!(resolved(&settings(Connection::Managed), &own).await, None);
        assert_eq!(
            resolved(&settings(Connection::Openrouter), &own).await,
            Some(ServiceConfig::OpenRouter {
                key: OpenRouterKey::Own(ServiceKey::new("sk-own")),
                model: OpenRouterModel::Gemma,
            })
        );
    }

    #[tokio::test]
    async fn the_managed_user_belongs_to_this_installation() {
        let discord = settings(Connection::Managed);
        let held = |installation| {
            [
                (names::OPENROUTER_MANAGED, KEY),
                (names::OPENROUTER_MANAGED_USER, "user"),
                (names::OPENROUTER_MANAGED_USER_INSTALLATION, installation),
            ]
        };
        assert_eq!(resolved(&discord, &held("here")).await, uses(Some("user")));
        assert_eq!(resolved(&discord, &held("elsewhere")).await, uses(None));
    }
}
