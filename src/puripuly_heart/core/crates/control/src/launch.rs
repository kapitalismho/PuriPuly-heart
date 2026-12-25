use puripuly_messages::UpdateInfo;

use crate::runtime::Runtime;
use crate::start::Control;

impl<R: Runtime> Control<R> {
    pub fn offer_update(&self, update: UpdateInfo) {
        self.shared.change(|core| core.launch.update = Some(update));
    }

    pub fn is_quiet(&self) -> bool {
        self.shared.look(|core| {
            core.launch.update.is_none()
                && !core.launch.founder_letter
                && !core.alerts.failed()
                && !core.accounts.signing_in()
        })
    }

    pub fn ask_for_star(&self) {
        self.shared.change(|core| core.launch.star_prompt = true);
    }
}
