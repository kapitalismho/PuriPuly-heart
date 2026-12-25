#[macro_use]
pub mod schema;
pub mod command;
pub mod photo;
pub mod renderer;
pub mod request;
pub mod session;
pub mod settings;
pub mod state;
pub mod text;

use serde::Serialize;

use schema::{Definitions, Described};

pub use command::*;
pub use schema::Invalid;
pub use session::*;
pub use settings::*;
pub use state::*;
pub use text::{Message, Need, NeedKind, Phrase, UnavailableReason, Value};

pub type Map = serde_json::Map<String, serde_json::Value>;

pub fn to_line(message: &impl Serialize) -> String {
    serde_json::to_string(message).expect("messages have string keys only")
}

inline_names! {
    enum Channel {
        Own = "self",
        Peer = "peer",
    }
}

fn definitions() -> Map {
    fn add<T: Described>(definitions: &mut Definitions) {
        T::describe(definitions);
    }
    let mut definitions = Definitions::default();
    for add in [
        add::<Message>,
        add::<Phrase>,
        add::<Need>,
        add::<OscConnection>,
        add::<Calibration>,
        add::<PhotoSelection>,
        add::<ChatboxSource>,
        add::<OverlayMode>,
        add::<VoiceHand>,
        add::<SettingsValues>,
        add::<AppState>,
        add::<Tile>,
        add::<DashboardState>,
        add::<Notice>,
        add::<Alert>,
        add::<SettingsState>,
        add::<ChoicesState>,
        add::<PresetsState>,
        add::<ModelsState>,
        add::<ExtensionsState>,
        add::<CredentialsState>,
        add::<AccountsState>,
        add::<PhotoState>,
        add::<CaptionsState>,
        add::<VoiceControlState>,
        add::<DirectLinkState>,
        add::<OscState>,
        add::<ConsentState>,
        add::<LaunchState>,
        add::<NavigationState>,
        add::<LiveState>,
        add::<ConversationEntry>,
        add::<ChatStatus>,
        add::<ChatReply>,
        add::<ChatChange>,
        add::<ChatState>,
        add::<ChatMessage>,
        add::<Operation>,
        add::<Sections>,
        add::<Collections>,
        add::<Command>,
        add::<InvitationResult>,
        add::<CommandResult>,
        add::<ClientMessage>,
        add::<ServerMessage>,
        add::<LaunchReport>,
    ] {
        add(&mut definitions);
    }
    definitions.finish()
}
