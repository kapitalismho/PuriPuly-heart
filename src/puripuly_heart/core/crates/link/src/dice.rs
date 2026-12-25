use crate::wire::{Field, Secret, Token, derive};

#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Dice {
    seed: Secret,
    rolls: u64,
}

impl Dice {
    pub fn new(seed: Secret) -> Self {
        Self { seed, rolls: 0 }
    }

    pub fn secret(&mut self) -> Secret {
        self.rolls += 1;
        derive(&self.seed, &[Field::Text(&self.rolls.to_string())])
    }

    pub fn token(&mut self) -> Token {
        let secret = self.secret();
        Token(std::array::from_fn(|index| secret[index]))
    }
}
