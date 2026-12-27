use std::collections::BTreeMap;

use puripuly_accounts::{HeldKey, Source, held_key};
use puripuly_base::{Failure, FailureCategory};
use puripuly_gemma::{Model, Selection};
use puripuly_secrets::{Secret, SecretStore, names};
use puripuly_settings::{
    CheckOutcome, Connection, Evidence, OPENAI_GPT_6_LUNA, QwenRegion, Settings, Translation,
    TranslationModel, VerifiedProvider,
};
use puripuly_signin::chatgpt;
use puripuly_translation::extension::Extensions;
use puripuly_translation::{
    CompatibleServer, IndexModel, KeyCheck, OpenRouterKey, OpenRouterModel, Secret as ServiceKey,
    ServiceConfig,
};
use puripuly_view::ManagedKey;
use puripuly_voice as voice;
use serde_json::{Map, Value, json};

const LONGEST_USER: usize = 256;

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

pub(crate) fn account(connection: &Connection) -> Option<Source> {
    match connection {
        Connection::Managed => Some(Source::Discord),
        Connection::ManagedChina => Some(Source::Qq),
        _ => None,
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
    let managed = account(&new.connection).is_some();
    same_details && (!managed || before.state.managed_connection == after.state.managed_connection)
}

fn own_key(translation: &Translation) -> Option<&'static str> {
    match (&translation.model, &translation.connection) {
        (_, connection) if account(connection).is_some() => None,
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
    let account = account(&translation.connection);
    match (&translation.model, &translation.connection) {
        (TranslationModel::IndexTranslate35b, _) => {
            Ok(ServiceConfig::IndexTranslate(IndexModel::Large))
        }
        (TranslationModel::IndexTranslate9b, _) => {
            Ok(ServiceConfig::IndexTranslate(IndexModel::Small))
        }
        (TranslationModel::ManagedGemma, Connection::Gpu) => Ok(ServiceConfig::Gemma(
            Selection::gpu(Model::E4b, &translation.gpu_device_id),
        )),
        (TranslationModel::ManagedGemma, _) => Ok(ServiceConfig::Gemma(Selection::cpu())),
        (TranslationModel::ManagedGemma26b, _) => Ok(ServiceConfig::Gemma(Selection::gpu(
            Model::Moe26b,
            &translation.gpu_device_id,
        ))),
        (TranslationModel::Gemma4, Connection::Managed) => {
            managed(settings, secrets, Source::Discord, OpenRouterModel::Gemma).await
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
        (TranslationModel::Gpt6Luna, Connection::Chatgpt) => {
            key(secrets, chatgpt::REFRESH_TOKEN).await?;
            Ok(ServiceConfig::ChatGpt)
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
    account: Source,
    model: OpenRouterModel,
) -> Result<ServiceConfig, Unusable> {
    let HeldKey::Usable(key) = account_key(settings, secrets, account).await else {
        return Err(Unusable::NotReady);
    };
    let key = ServiceKey::new(key.expose());
    let user = managed_user(settings, secrets).await;
    Ok(ServiceConfig::OpenRouter {
        key: OpenRouterKey::Managed { key, user },
        model,
    })
}

async fn account_key(settings: &Settings, secrets: &SecretStore, account: Source) -> HeldKey {
    let connection = &settings.state.managed_connection;
    let claims = &connection.local_managed_claim_sources;
    if claims.contains(&account.other().claim()) {
        return HeldKey::Conflict;
    }
    held_key(account, connection, secrets).await
}

pub(crate) async fn managed_key(
    settings: &Settings,
    secrets: &SecretStore,
    account: Source,
) -> ManagedKey {
    match account_key(settings, secrets, account).await {
        HeldKey::Usable(_) => ManagedKey::Ready,
        HeldKey::Missing => ManagedKey::Missing,
        HeldKey::Conflict => ManagedKey::Conflict,
        HeldKey::Unreadable(_) => ManagedKey::Unreadable,
    }
}

pub async fn trial_key(
    settings: &Settings,
    secrets: &SecretStore,
    account: Source,
) -> Result<Option<voice::TrialKey>, Failure> {
    match account_key(settings, secrets, account).await {
        HeldKey::Usable(key) => Ok(Some(voice::TrialKey {
            key,
            user: managed_user(settings, secrets).await,
        })),
        HeldKey::Missing | HeldKey::Conflict => Ok(None),
        HeldKey::Unreadable(failure) => Err(failure),
    }
}

async fn present(secrets: &SecretStore, name: &str) -> Result<Option<Secret>, Failure> {
    Ok(secrets.get(name).await?.filter(|value| !value.is_blank()))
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

pub(crate) fn qwen_key(region: QwenRegion) -> &'static str {
    match region {
        QwenRegion::Beijing => names::ALIBABA_BEIJING,
        QwenRegion::Singapore => names::ALIBABA_SINGAPORE,
    }
}

fn qwen_base_url(settings: &Settings, of: QwenRegion) -> Option<String> {
    let host = settings.intent.translation.qwen.endpoint(of).host(of)?;
    Some(format!("https://{host}/compatible-mode/v1"))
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
        let host = endpoint.host(of).unwrap_or_default();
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
    verified(provider, name, key, context)
}

pub(crate) fn openrouter_proof(key: &Secret) -> Evidence {
    let context = [("flow", "openrouter_pkce"), ("launch_source", "cli")];
    verified(
        VerifiedProvider::Openrouter,
        names::OPENROUTER,
        key,
        context
            .map(|(name, value)| (name.to_owned(), value.into()))
            .into_iter()
            .collect(),
    )
}

fn verified(
    provider: VerifiedProvider,
    name: &str,
    key: &Secret,
    context: Map<String, Value>,
) -> Evidence {
    Evidence {
        outcome: CheckOutcome::Verified,
        provider: provider.as_str().to_owned(),
        secret_key: name.to_owned(),
        secret_revision: None,
        secret_fingerprint: Some(key.fingerprint()),
        verifier_context: context,
        verifier_evidence: Map::from_iter([("source".to_owned(), "provider_verifier".into())]),
    }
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
    use puripuly_settings::EndpointMode;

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
    fn alibaba_is_asked_at_the_chosen_address_and_the_proof_names_its_host() {
        use EndpointMode::{LegacyShared, WorkspaceDedicated};
        use QwenRegion::{Beijing, Singapore};
        let own = "my-space.ap-southeast-1.maas.aliyuncs.com";
        for (region, mode, api_host, host) in [
            (Beijing, LegacyShared, "", "dashscope.aliyuncs.com"),
            (Singapore, LegacyShared, "", "dashscope-intl.aliyuncs.com"),
            (Singapore, WorkspaceDedicated, own, own),
            (Beijing, WorkspaceDedicated, "", ""),
        ] {
            let mut settings = Settings::default();
            let endpoint = settings.intent.translation.qwen.endpoint_mut(region);
            endpoint.endpoint_mode = mode;
            endpoint.api_host = api_host.to_owned();
            let provider = region.verified_provider();
            let expected = (!host.is_empty()).then(|| {
                crate::runtime::KeyCheck::Translation(KeyCheck::Qwen {
                    base_url: format!("https://{host}/compatible-mode/v1"),
                    model: "qwen3.8-flash".to_owned(),
                })
            });
            assert_eq!(key_check(&settings, provider), expected);
            let key = Secret::from(KEY.to_owned());
            let proof = proof(&settings, provider, qwen_key(region), &key).verifier_context;
            assert_eq!(proof["host"], host);
            assert_eq!(proof["base_url"], format!("https://{host}/api/v1"));
        }
    }

    #[tokio::test]
    async fn two_issued_keys_are_a_conflict_and_the_users_own_key_is_not_an_issued_one() {
        let folder = tempfile::tempdir().unwrap();
        let both = [
            (names::OPENROUTER_MANAGED, KEY),
            (names::OPENROUTER_MANAGED_QQ, "other"),
        ];
        let secrets = store(&folder, &both).await;
        for account in [Source::Discord, Source::Qq] {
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
