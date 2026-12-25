use puripuly_messages::{Choice, FieldRule, Message, Need, Phrase, Scalar, UnavailableReason};

use crate::text::known;

pub(crate) trait ChoiceBuilder: Sized {
    fn text(value: impl Into<String>) -> Self;
    fn number(value: u32) -> Self;
    fn label(self, label: impl Into<String>) -> Self;
    fn named(self, name: &str) -> Self;
    fn described(self, id: String) -> Self;
    fn within(self, section: &str) -> Self;
    fn blocked(self, reasons: Option<&Vec<UnavailableReason>>) -> Self;
    fn because(self, reason: Option<Message>) -> Self;
    fn refused(self, reason: Option<Message>) -> Self;
}

fn choice(value: Scalar) -> Choice {
    Choice {
        value,
        selectable: true,
        available: true,
        label: None,
        name: None,
        description: None,
        section: None,
        reason: None,
        needs: None,
        count: None,
    }
}

impl ChoiceBuilder for Choice {
    fn text(value: impl Into<String>) -> Self {
        choice(Scalar::Text(value.into()))
    }

    fn number(value: u32) -> Self {
        choice(Scalar::Number(value.into()))
    }

    fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(Message::new(label));
        self
    }

    fn named(mut self, name: &str) -> Self {
        self.name = Some(name.to_owned());
        self
    }

    fn described(mut self, id: String) -> Self {
        self.description = known(&id).then(|| Phrase::Message(Message::new(id)));
        self
    }

    fn within(mut self, section: &str) -> Self {
        self.section = Some(Message::new(section));
        self
    }

    fn blocked(mut self, reasons: Option<&Vec<UnavailableReason>>) -> Self {
        let Some((first, _)) = reasons.and_then(|reasons| reasons.split_first()) else {
            return self;
        };
        self.needs = reasons
            .into_iter()
            .flatten()
            .find_map(|reason| reason.needs.clone());
        self.because(Some(first.message.clone()))
    }

    fn because(mut self, reason: Option<Message>) -> Self {
        self.available = self.selectable && reason.is_none();
        self.reason = reason;
        self
    }

    fn refused(mut self, reason: Option<Message>) -> Self {
        self.selectable = reason.is_none();
        self.because(reason)
    }
}

pub(crate) trait RuleBuilder: Sized {
    fn free() -> Self;
    fn listed(options: Vec<Choice>) -> Self;
    fn applies(self, applies: bool, otherwise: &str) -> Self;
    fn range(self, minimum: f64, maximum: Option<f64>, step: Option<f64>) -> Self;
    fn needing(self, needs: Option<Need>) -> Self;
}

impl RuleBuilder for FieldRule {
    fn free() -> Self {
        Self {
            applies: true,
            options: None,
            reason: None,
            needs: None,
            minimum: None,
            maximum: None,
            step: None,
            max_items: None,
            max_length: None,
        }
    }

    fn listed(options: Vec<Choice>) -> Self {
        Self {
            options: Some(options),
            ..Self::free()
        }
    }

    fn applies(mut self, applies: bool, otherwise: &str) -> Self {
        self.applies = applies;
        self.reason = (!applies).then(|| Message::new(otherwise));
        self
    }

    fn range(mut self, minimum: f64, maximum: Option<f64>, step: Option<f64>) -> Self {
        self.minimum = Some(minimum);
        self.maximum = maximum;
        self.step = step;
        self
    }

    fn needing(mut self, needs: Option<Need>) -> Self {
        self.needs = needs;
        self
    }
}
