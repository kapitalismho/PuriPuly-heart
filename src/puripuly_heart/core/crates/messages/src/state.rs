use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::schema::{Definitions, Described};
use crate::{Calibration, Channel, Message, Need, Phrase, SettingsValues};

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Scalar {
    Text(String),
    Number(serde_json::Number),
}

impl Described for Scalar {
    fn describe(_: &mut Definitions) -> serde_json::Value {
        json!({ "anyOf": [{ "type": "string" }, { "type": "number" }] })
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct PresetValues(pub BTreeMap<String, String>);

impl Described for PresetValues {
    fn describe(definitions: &mut Definitions) -> serde_json::Value {
        definitions.define("PresetValues", BTreeMap::<String, String>::describe)
    }
}

inline_names! {
    enum AppPhase {
        Ready = "ready",
    }
    enum TileState {
        Off = "off",
        Starting = "starting",
        On = "on",
        Warning = "warning",
    }
    enum MicrophoneWay {
        Wasapi = "wasapi",
        Converted = "converted",
        Mme = "mme",
    }
    enum AlertTone {
        Info = "info",
        Error = "error",
    }
    enum PresetSlotState {
        Checking = "checking",
        Empty = "empty",
        Unavailable = "unavailable",
        Running = "running",
        NotRunning = "not_running",
        Modified = "modified",
        Saved = "saved",
    }
    enum Verification {
        Unverified = "unverified",
        Verifying = "verifying",
        Verified = "verified",
        Failed = "failed",
    }
    enum ManagedSignIn {
        Qq = "qq",
        Discord = "discord",
    }
    enum SignInPhase {
        Starting = "starting",
        AuthorizationRequired = "authorization_required",
        CallbackReceived = "callback_received",
        RecoveryStarted = "recovery_started",
    }
    enum CaptionsRecoveryKind {
        Reopen = "reopen",
        Retry = "retry",
    }
    enum VoicePhase {
        Idle = "idle",
        Listening = "listening",
        Heard = "heard",
    }
    enum LinkState {
        None = "none",
        Direct = "direct",
        Linked = "linked",
    }
    enum DirectLinkMode {
        Off = "off",
        Auto = "auto",
        Manual = "manual",
    }
    enum ReceiveRoute {
        Off = "off",
        Waiting = "waiting",
        Connecting = "connecting",
        Direct = "direct",
        GameAudio = "game_audio",
    }
    enum LiveStatus {
        Active = "active",
        Complete = "complete",
        Failed = "failed",
        Cancelled = "cancelled",
        Expired = "expired",
    }
    enum LinkSpeechKind {
        Original = "original",
        Translation = "translation",
    }
    enum ReportStatus {
        Offered = "offered",
        Sending = "sending",
        Sent = "sent",
        Failed = "failed",
    }
    enum ChatMessageKind {
        User = "user",
        Assistant = "assistant",
        Notice = "notice",
        Reset = "reset",
    }
    enum OperationStatus {
        Running = "running",
        Applied = "applied",
        Noop = "noop",
        Degraded = "degraded",
        Failed = "failed",
        PersistenceFailed = "persistence_failed",
        Rejected = "rejected",
        Cancelled = "cancelled",
        Interrupted = "interrupted",
        ActionRequired = "action_required",
    }
}

tagged_union! {
    ChatCard by "kind" {
        KeyEntry(ChatKeyEntryCard) = "key_entry",
        Change(ChatChangeCard) = "change",
        Report(ChatReportCard) = "report",
        Account(ChatAccountCard) = "account",
        Key(ChatKeyCard) = "key",
    }
}

objects! {
    struct AppState {
        phase: AppPhase,
        core_version: String,
        instance_id: String,
        attended: bool,
        log_directory: String,
    }
    struct Tile ("On is what the person asked for; state is what is happening.") {
        on: bool,
        state: TileState,
        code: Option<String>,
        message: Option<Message>,
        needs: Option<Need>,
    }
    #[derive(Eq)]
    struct SoundDevice ("way: how Windows opens a microphone; an output has none. fallback: it stands in for the chosen device.") {
        name: String,
        way: Option<MicrophoneWay>,
        fallback: bool,
    }
    struct CaptureTile ("local_alternative: recognition.use_local gets past the problem. retry: audio.retry may. device: the one in use now, left out while there is none.") {
        on: bool,
        state: TileState,
        code: Option<String>,
        message: Option<Message>,
        needs: Option<Need>,
        local_alternative: bool,
        retry: bool,
    } optional {
        device: SoundDevice,
    }
    struct DashboardState {
        talk: CaptureTile,
        listen: CaptureTile,
        translation: Tile,
        captions: Tile,
        direct_link_active: bool,
    }
    struct NoticeAction {
        id: String,
        label: Option<Message>,
    }
    struct Notice {
        id: String,
        message: Message,
        tone: String,
        progress_percent: Option<u8>,
        working: bool,
        action: Option<NoticeAction>,
    }
    struct Alert {
        id: String,
        message: Message,
        tone: AlertTone,
        diagnostic_id: Option<String>,
    }
    struct SettingsState {
        revision: i64,
        values: SettingsValues,
        withheld: Vec<String>,
    }
    struct Choice as "Option" ("selectable: may be chosen. available: works as things are now; if not, reason says why. name is shown as it is when there is no label.") {
        value: Scalar,
        selectable: bool,
        available: bool,
    } optional {
        label: Message,
        name: String,
        description: Phrase,
        section: Message,
        reason: Message,
        needs: Need,
        count: u32,
    }
    struct FieldRule ("What a setting accepts now. A setting that does not apply has no effect with the current choices.") {
        applies: bool,
    } optional {
        options: Vec<Choice>,
        reason: Message,
        needs: Need,
        minimum: f64,
        maximum: f64,
        step: f64,
        max_items: u32,
        max_length: u32,
    }
    struct NumberRange {
        minimum: f64,
        maximum: f64,
    }
    struct TextScale {
        value: f64,
        label: Message,
    }
    struct CalibrationChoices {
        anchors: Vec<Choice>,
        distance: NumberRange,
        offset_step: f64,
        text_scales: Vec<TextScale>,
    }
    struct ChoicesState ("checked is false until availability has been inspected once.") {
        checked: bool,
        fields: BTreeMap<String, FieldRule>,
        calibration: CalibrationChoices,
        gpu_discovered: bool,
        recent_languages: Vec<String>,
    }
    struct PresetSlot {
        slot: u8,
        alias: String,
        revision: i64,
        state: PresetSlotState,
        active: bool,
        reasons: Vec<Message>,
        needs: Option<Need>,
        values: Option<PresetValues>,
    }
    struct PresetsState {
        active_slot: Option<u8>,
        slots: Vec<PresetSlot>,
    }
    struct ModelEntry {
        id: String,
        name: String,
        description: Option<Message>,
        purpose: String,
        size_bytes: u64,
        status: String,
        progress_percent: Option<u8>,
        failure: Option<Message>,
        required_files: Vec<String>,
        can_download: bool,
        can_import: bool,
        can_delete: bool,
        can_cancel: bool,
    }
    struct ModelsState {
        busy: bool,
        blocked: Option<Message>,
        entries: Vec<ModelEntry>,
    }
    struct ExtensionProblem ("detail is the technical reason, in English.") {
        file: String,
        detail: String,
    }
    struct ExtensionsState ("Custom HTTP API files are read from directory; extensions.reload reads them again.") {
        directory: String,
        message: Option<Message>,
        problems: Vec<ExtensionProblem>,
    }
    struct CredentialLink {
        kind: String,
        url: String,
    }
    struct Credential ("Whether a secret is saved and works. The secret itself is never sent.") {
        id: String,
        provider: Option<String>,
        label: Option<Message>,
        name: Option<String>,
        present: bool,
        verifiable: bool,
        verification: Verification,
        message: Option<Message>,
        links: Vec<CredentialLink>,
    }
    struct CredentialsState {
        readable: bool,
        entries: Vec<Credential>,
    }
    struct ChatGptAccount {
        signed_in: bool,
        email: Option<String>,
        in_progress: bool,
        sign_in_required: bool,
    }
    struct ManagedAccount {
        provider: Option<String>,
        available: bool,
        selected: bool,
        credential_present: bool,
        in_progress: bool,
        trial: Option<String>,
        remaining_visible: bool,
        remaining_percent: Option<u8>,
        sign_in_with: Option<ManagedSignIn>,
    }
    struct OpenRouterAccount {
        in_progress: bool,
    }
    struct SignIn {
        provider: String,
        phase: SignInPhase,
        authorization_url: Option<String>,
    }
    struct AccountsState {
        chatgpt: ChatGptAccount,
        managed: ManagedAccount,
        openrouter: OpenRouterAccount,
        sign_in: Option<SignIn>,
    }
    struct PhotoState {
        route: String,
        available: String,
        remaining: Option<i64>,
        allowance: Option<i64>,
        helium_remaining: Option<i64>,
        coordinates: Option<String>,
        can_test_coordinates: bool,
        testing: bool,
    }
    struct CaptionsRecovery {
        id: CaptionsRecoveryKind,
        message: Message,
        label: Message,
    }
    struct CaptionsState ("calibration is the unsaved placement while the person is adjusting it.") {
        target: Option<String>,
        effective_target: Option<String>,
        lifecycle: Option<String>,
        running: bool,
        visible: Option<bool>,
        failure_code: Option<String>,
        recovery: Option<CaptionsRecovery>,
        locked: bool,
        can_lock: bool,
        calibration: Option<Calibration>,
    }
    struct VoiceLine {
        text: Phrase,
        kind: String,
        reason: Option<Phrase>,
    }
    struct VoiceOutcome {
        id: String,
        lines: Vec<VoiceLine>,
        note: Option<Phrase>,
    }
    struct VoiceControlState {
        enabled: bool,
        available: bool,
        ready: bool,
        problem: Option<Message>,
        phase: VoicePhase,
        result: Option<VoiceOutcome>,
    }
    struct LinkPerson {
        number: u32,
        name: Option<String>,
        link: LinkState,
        palette_index: Option<u32>,
        note: Option<Message>,
    }
    struct DirectLinkState {
        available: bool,
        active: bool,
        mode: DirectLinkMode,
        receive_route: ReceiveRoute,
        outgoing_ready: bool,
        notice_accepted: bool,
        people: Vec<LinkPerson>,
        can_invite: bool,
        can_leave: bool,
        message: Option<Message>,
        passing: bool,
        blocked: Option<Message>,
    }
    struct OscState {
        mode: Option<String>,
        availability: String,
        effective_mode: String,
        send_port: Option<u16>,
        receive_port: Option<u16>,
        discovered: bool,
    }
    struct ConsentState {
        peer_translation: Option<bool>,
        direct_link: bool,
        voice_guide_seen: bool,
        telemetry: bool,
    }
    struct UpdateInfo {
        version: String,
        url: String,
        notes: String,
    }
    struct LaunchState {
        first_run: bool,
        founder_letter: bool,
        update: Option<UpdateInfo>,
        star_prompt: bool,
    }
    struct NavigationState ("Where Puri chat asked the window to go. Each request raises sequence.") {
        sequence: u64,
        section: Option<String>,
        provider: Option<String>,
    }
    struct LiveSource {
        text: String,
        language: Option<String>,
    }
    struct LiveTurn {
        id: Option<String>,
        source: Option<LiveSource>,
        translations: Vec<LiveSource>,
        status: LiveStatus,
    }
    struct LinkSpeech {
        number: u32,
        turn: String,
        kind: LinkSpeechKind,
        text: String,
    }
    struct VoiceCommand {
        id: String,
        text: String,
    }
    struct LiveState {
        own = "self": Option<LiveTurn>,
        peer: Option<LiveTurn>,
        latest: Option<Channel>,
        direct_link: Vec<LinkSpeech>,
        voice_command: Option<VoiceCommand>,
    }
    struct ReadingSpan {
        text: String,
        reading: Option<String>,
        language: Option<String>,
    }
    struct ConversationText {
        text: String,
        language: Option<String>,
        readings: Option<Vec<ReadingSpan>>,
        readings_pending: bool,
    }
    struct ConversationEntry {
        id: String,
        time: String,
        channel: Channel,
        origin: Option<Message>,
        active: bool,
        source: Vec<ConversationText>,
        translations: Vec<ConversationText>,
        failed: bool,
    }
    struct ChatStatus {
        parts: Vec<Phrase>,
        busy: bool,
    }
    struct ChatReply {
        id: String,
        lines: Vec<String>,
    }
    struct ChatChange {
        label: Phrase,
        before: Vec<Phrase>,
        after: Vec<Phrase>,
        long: bool,
    }
    struct ChatKeyEntryCard {
        id: String,
        dismissible: bool,
        provider: String,
        console_action: Option<String>,
        failed: bool,
    }
    struct ChatChangeCard {
        id: String,
        dismissible: bool,
        changes: Vec<ChatChange>,
    }
    struct ChatReportCard {
        id: String,
        dismissible: bool,
        status: ReportStatus,
        ticket: Option<String>,
    }
    struct ChatAccountCard {
        id: String,
        dismissible: bool,
        provider: String,
        action: String,
    }
    struct ChatKeyCard {
        id: String,
        dismissible: bool,
        provider: String,
        action: String,
    }
    struct ChatDictation {
        active: bool,
        text: String,
    }
    struct ChatState {
        enabled: bool,
        unavailable: Option<Message>,
        busy: bool,
        status: Option<ChatStatus>,
        reply: Option<ChatReply>,
        cards: Vec<ChatCard>,
        dictation: ChatDictation,
    }
    struct ChatMessage {
        id: String,
        kind: ChatMessageKind,
        archived: bool,
        greets: bool,
        lines: Vec<String>,
        message: Option<Message>,
        status: Vec<Phrase>,
    }
    struct Operation ("One command any client issued. field names the setting a rejection is about.") {
        id: String,
        command: String,
        status: OperationStatus,
        progress_percent: Option<u8>,
        code: Option<String>,
        message: Option<Message>,
        field: Option<String>,
        needs: Option<Need>,
        diagnostic_id: Option<String>,
    }
    struct Sections ("live needs the conversation feed and chat needs the chat feed; every client gets the rest.") {
    } optional {
        app: Arc<AppState>,
        dashboard: Arc<DashboardState>,
        notices: Arc<Vec<Notice>>,
        alerts: Arc<Vec<Alert>>,
        settings: Arc<SettingsState>,
        choices: Arc<ChoicesState>,
        presets: Arc<PresetsState>,
        models: Arc<ModelsState>,
        extensions: Arc<ExtensionsState>,
        credentials: Arc<CredentialsState>,
        accounts: Arc<AccountsState>,
        photo: Arc<PhotoState>,
        captions: Arc<CaptionsState>,
        voice_control: Arc<VoiceControlState>,
        direct_link: Arc<DirectLinkState>,
        osc: Arc<OscState>,
        consent: Arc<ConsentState>,
        launch: Arc<LaunchState>,
        navigation: Arc<NavigationState>,
        live: Arc<LiveState>,
        chat: Arc<ChatState>,
    }
    struct ConversationUpdate {
        reset: bool,
        drop: Vec<String>,
        put: Vec<Arc<ConversationEntry>>,
        order: Option<Vec<String>>,
    }
    struct ChatMessagesUpdate {
        reset: bool,
        drop: Vec<String>,
        put: Vec<Arc<ChatMessage>>,
        order: Option<Vec<String>>,
    }
    struct OperationsUpdate {
        reset: bool,
        drop: Vec<String>,
        put: Vec<Arc<Operation>>,
        order: Option<Vec<String>>,
    }
    struct Collections ("For each list: clear it if reset, remove drop, add or replace put by id, then arrange by order when given; otherwise new items go last.") {
    } optional {
        conversation: ConversationUpdate,
        chat_messages: ChatMessagesUpdate,
        operations: OperationsUpdate,
    }
}
