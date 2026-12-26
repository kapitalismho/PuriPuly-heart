use std::sync::Arc;

use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::schema::{self, Definitions, Described, Object};
use crate::{
    Channel, ChoicesState, Map, RefusalCode, RefusalError, Scalar, SettingsChanges, SettingsValues,
};

inline_names! {
    enum CalibrationAction {
        Begin = "begin",
        Change = "change",
        Apply = "apply",
        Cancel = "cancel",
    }
    enum CalibrationField {
        Anchor = "anchor",
        OffsetX = "offset_x",
        OffsetY = "offset_y",
        Distance = "distance",
        TextScale = "text_scale",
    }
    enum GpuAction {
        Rediscover = "rediscover",
        Restart = "restart",
    }
    enum SignInProvider {
        Chatgpt = "chatgpt",
        Discord = "discord",
        Qq = "qq",
        Openrouter = "openrouter",
    }
    enum LaunchItem {
        FounderLetter = "founder_letter",
        Update = "update",
        StarPrompt = "star_prompt",
    }
}

objects! {
    struct NoArguments {
    }
    struct CaptureSetArguments {
        channel: Channel,
        enabled: bool,
    } optional {
        accept_terms: bool,
    }
    struct TranslationSetArguments {
        enabled: bool,
    }
    struct OverlaySetArguments {
        enabled: bool,
    }
    struct OverlayLockArguments {
        locked: bool,
    }
    struct OverlayCalibrateArguments {
        action: CalibrationAction,
    } optional {
        field: CalibrationField,
        value: Scalar,
    }
    struct TextSubmitArguments [private] {
        text: String ["maxLength": 65536],
    }
    struct TypingSetArguments {
        active: bool,
    }
    struct SettingsApplyArguments [private] {
        changes: Box<SettingsChanges>,
    }
    struct SettingsPreviewArguments ("What the app would show with these changes on top of the current settings, or of a preset. Changes nothing.") [private] {
        changes: Box<SettingsChanges>,
    } optional {
        slot: u8 ["minimum": 1, "maximum": 3],
    }
    struct LanguagesSwapArguments {
        channel: Channel,
    }
    struct RecognitionUseLocalArguments {
        channel: Channel,
    }
    struct PresetsApplyArguments {
        slot: u8 ["minimum": 1, "maximum": 3],
        slot_revision: i64,
    }
    struct PresetsSaveArguments ("Saves the current settings, or changes on top of them or of the preset named by base.") [private] {
        slot: u8 ["minimum": 1, "maximum": 3],
        slot_revision: i64,
    } optional {
        changes: Box<SettingsChanges>,
        base: u8 ["minimum": 1, "maximum": 3],
        swap: Channel,
    }
    struct PresetsActivateArguments {
        slot: Option<u8> ["minimum": 1, "maximum": 3],
    }
    struct PresetsClearArguments {
        slot: u8 ["minimum": 1, "maximum": 3],
        slot_revision: i64,
    }
    struct PresetsRenameArguments [private] {
        slot: u8 ["minimum": 1, "maximum": 3],
        slot_revision: i64,
        alias: String ["maxLength": 4096],
    }
    struct ModelsDownloadArguments {
        model: String,
    } optional {
        source: String,
    }
    struct ModelsImportArguments {
        model: String,
        directory: String ["maxLength": 4096],
    }
    struct ModelsDeleteArguments {
        model: String,
    }
    struct ModelsCancelArguments {
        model: String,
    }
    struct GpuActArguments {
        action: GpuAction,
    }
    struct CredentialsSetArguments ("The value is write-only: it never appears in state, results or logs.") [private] {
        credential: String,
        value: String ["maxLength": 65536],
    }
    struct CredentialsClearArguments {
        credential: String,
    }
    struct CredentialsVerifyArguments {
        credential: String,
    }
    struct CredentialsRevealArguments {
        credential: String,
    }
    struct AccountsSignInArguments [private] {
        provider: SignInProvider,
    } optional {
        open_browser: bool,
        qq_identity: String ["maxLength": 4096],
        credential: String ["maxLength": 65536],
        enable_translation: bool,
        select_translation: bool,
    }
    struct AccountsSignOutArguments {
        provider: SignInProvider,
    }
    struct DirectLinkStartArguments {
    } optional {
        accept_notice: bool,
    }
    struct DirectLinkJoinArguments [private] {
        invitation: String ["maxLength": 65536],
    }
    struct ChatSendArguments [private] {
        text: String ["maxLength": 65536],
    } optional {
        diagnostic_id: String,
    }
    struct ChatConfirmArguments {
        card: String,
    }
    struct ChatDismissArguments {
        card: String,
    }
    struct ChatEnterKeyArguments [private] {
        card: String,
        value: String ["maxLength": 65536],
    }
    struct ChatSendReportArguments {
        card: String,
    }
    struct ChatOpenSetupArguments {
        action: String,
    }
    struct ChatDictationStartArguments [private] {
    } optional {
        base: String ["maxLength": 65536],
    }
    struct ChatDictationStopArguments {
    } optional {
        send: bool,
    }
    struct LaunchDismissArguments {
        item: LaunchItem,
    } optional {
        opened: bool,
    }
    struct AlertsDismissArguments {
        alert: String,
    }
    struct InvitationResult [private] {
        invitation: String,
    }
    struct PreviewResult [private] {
        values: Box<SettingsValues>,
        choices: Arc<ChoicesState>,
    }
    struct SetupResult ("Open url in the browser, or start signing in with sign_in.") {
        url: Option<String>,
        sign_in: Option<String>,
    }
    struct RevealResult ("The saved secret, for the person who asked to see it.") [private] {
        value: String,
    }
    struct DictationResult [private] {
        text: String,
    }
}

macro_rules! arguments {
    () => {
        NoArguments
    };
    ($arguments:ident) => {
        $arguments
    };
}

macro_rules! definition {
    () => {
        "NoArguments"
    };
    ($arguments:ident) => {
        stringify!($arguments)
    };
}

fn invalid(detail: impl ToString) -> RefusalError {
    RefusalError {
        code: RefusalCode::InvalidArguments,
        detail: Some(detail.to_string()),
    }
}

fn typed<T: DeserializeOwned>(arguments: Value) -> Result<T, RefusalError> {
    serde_json::from_value(arguments).map_err(|_| invalid("$: unexpected value"))
}

macro_rules! commands {
    ($($variant:ident $(($arguments:ident))? = $name:literal,)*) => {
        #[derive(Clone, PartialEq)]
        pub enum Command {
            $($variant $(($arguments))?,)*
        }

        impl std::fmt::Debug for Command {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str(self.name())
            }
        }

        impl Command {
            pub const NAMES: &[&str] = &[$($name),*];

            pub fn name(&self) -> &'static str {
                match self {
                    $(Self::$variant { .. } => $name,)*
                }
            }

            pub fn decode(name: &str, arguments: Map) -> Result<Self, RefusalError> {
                let arguments = Value::Object(arguments);
                match name {
                    $($name => {
                        schema::check(definition!($($arguments)?), &arguments).map_err(invalid)?;
                        Ok(Self::$variant $((typed::<$arguments>(arguments)?))?)
                    })*
                    _ => Err(RefusalError {
                        code: RefusalCode::UnknownCommand,
                        detail: Some(name.chars().take(64).collect()),
                    }),
                }
            }
        }

        impl Described for Command {
            fn describe(definitions: &mut Definitions) -> Value {
                definitions.define("CommandArguments", |definitions| {
                    let mut object = Object::new(Some(
                        "Every command and what it takes. Exactly these names are accepted.",
                    ));
                    $(object.optional($name, <arguments!($($arguments)?)>::describe(definitions));)*
                    object.finish()
                })
            }
        }
    };
}

commands! {
    AppStop = "app.stop",
    CaptureSet(CaptureSetArguments) = "capture.set",
    TranslationSet(TranslationSetArguments) = "translation.set",
    OverlaySet(OverlaySetArguments) = "overlay.set",
    OverlayLock(OverlayLockArguments) = "overlay.lock",
    OverlayPositionReset = "overlay.position.reset",
    OverlayCalibrate(OverlayCalibrateArguments) = "overlay.calibrate",
    TextSubmit(TextSubmitArguments) = "text.submit",
    TypingSet(TypingSetArguments) = "typing.set",
    SettingsApply(SettingsApplyArguments) = "settings.apply",
    SettingsPreview(SettingsPreviewArguments) = "settings.preview",
    LanguagesSwap(LanguagesSwapArguments) = "languages.swap",
    PromptReset = "prompt.reset",
    RecognitionUseLocal(RecognitionUseLocalArguments) = "recognition.use_local",
    PresetsApply(PresetsApplyArguments) = "presets.apply",
    PresetsSave(PresetsSaveArguments) = "presets.save",
    PresetsActivate(PresetsActivateArguments) = "presets.activate",
    PresetsClear(PresetsClearArguments) = "presets.clear",
    PresetsRename(PresetsRenameArguments) = "presets.rename",
    ModelsDownload(ModelsDownloadArguments) = "models.download",
    ModelsImport(ModelsImportArguments) = "models.import",
    ModelsDelete(ModelsDeleteArguments) = "models.delete",
    ModelsCancel(ModelsCancelArguments) = "models.cancel",
    ModelsRefresh = "models.refresh",
    GemmaCancel = "gemma.cancel",
    GpuDiscover = "gpu.discover",
    GpuAct(GpuActArguments) = "gpu.act",
    CredentialsSet(CredentialsSetArguments) = "credentials.set",
    CredentialsClear(CredentialsClearArguments) = "credentials.clear",
    CredentialsVerify(CredentialsVerifyArguments) = "credentials.verify",
    CredentialsReveal(CredentialsRevealArguments) = "credentials.reveal",
    AccountsSignIn(AccountsSignInArguments) = "accounts.sign_in",
    AccountsCancelSignIn = "accounts.cancel_sign_in",
    AccountsSignOut(AccountsSignOutArguments) = "accounts.sign_out",
    AccountsRefresh = "accounts.refresh",
    ExtensionsReload = "extensions.reload",
    PhotoTestCoordinates = "photo.test_coordinates",
    PhotoRefresh = "photo.refresh",
    AudioRetry = "audio.retry",
    AudioRefreshDevices = "audio.refresh_devices",
    OscRetry = "osc.retry",
    DirectLinkStart(DirectLinkStartArguments) = "direct_link.start",
    DirectLinkStop = "direct_link.stop",
    DirectLinkLeave = "direct_link.leave",
    DirectLinkInvite = "direct_link.invite",
    DirectLinkJoin(DirectLinkJoinArguments) = "direct_link.join",
    ChatPrepare = "chat.prepare",
    ChatSend(ChatSendArguments) = "chat.send",
    ChatCancel = "chat.cancel",
    ChatReset = "chat.reset",
    ChatConfirm(ChatConfirmArguments) = "chat.confirm",
    ChatDismiss(ChatDismissArguments) = "chat.dismiss",
    ChatEnterKey(ChatEnterKeyArguments) = "chat.enter_key",
    ChatSendReport(ChatSendReportArguments) = "chat.send_report",
    ChatOpenSetup(ChatOpenSetupArguments) = "chat.open_setup",
    ChatDictationStart(ChatDictationStartArguments) = "chat.dictation.start",
    ChatDictationStop(ChatDictationStopArguments) = "chat.dictation.stop",
    LaunchDismiss(LaunchDismissArguments) = "launch.dismiss",
    AlertsDismiss(AlertsDismissArguments) = "alerts.dismiss",
}

macro_rules! results {
    ($($variant:ident($kind:ty) = $name:literal,)*) => {
        #[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
        #[serde(untagged)]
        pub enum CommandResult {
            $($variant($kind),)*
        }

        impl Described for CommandResult {
            fn describe(definitions: &mut Definitions) -> Value {
                definitions.define("CommandResults", |definitions| {
                    let mut object = Object::new(Some(
                        "What a finished command returns besides its operation. Every other command returns null.",
                    ));
                    $(object.optional($name, <$kind>::describe(definitions));)*
                    object.finish()
                });
                json!({ "type": "object" })
            }
        }
    };
}

results! {
    Preview(PreviewResult) = "settings.preview",
    Reveal(RevealResult) = "credentials.reveal",
    Invitation(InvitationResult) = "direct_link.invite",
    Setup(SetupResult) = "chat.open_setup",
    Dictation(DictationResult) = "chat.dictation.stop",
}
