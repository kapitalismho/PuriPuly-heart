mod common;
mod own;
mod peer;

use std::collections::{HashSet, VecDeque};
use std::fmt::Debug;
use std::hash::{BuildHasher, BuildHasherDefault, DefaultHasher, Hash};

const MOST_STATES: usize = 20_000;

trait World: Clone + Hash + Sized {
    type Act: Copy + Debug;

    fn acts(&self) -> Vec<Self::Act>;
    fn act(&mut self, act: Self::Act) -> Result<(), String>;
    fn at_rest(&self) -> Result<(), String>;
}

fn explore<W: World>(name: &str, start: W) {
    let hasher = BuildHasherDefault::<DefaultHasher>::default();
    let mut seen = HashSet::from([hasher.hash_one(&start)]);
    let mut from: Vec<(usize, Option<W::Act>)> = vec![(0, None)];
    let mut queue = VecDeque::from([(0, start)]);
    let path = |from: &[(usize, Option<W::Act>)], mut at: usize| {
        let mut path = Vec::new();
        while let (before, Some(act)) = from[at] {
            path.push(act);
            at = before;
        }
        path.reverse();
        path
    };
    while let Some((at, world)) = queue.pop_front() {
        if let Err(rule) = world.at_rest() {
            panic!(
                "{name}: {rule}: {:?} ({} states)",
                path(&from, at),
                from.len()
            );
        }
        for act in world.acts() {
            let mut next = world.clone();
            if let Err(rule) = next.act(act) {
                panic!(
                    "{name}: {rule}: {:?}, {act:?} ({} states)",
                    path(&from, at),
                    from.len()
                );
            }
            if from.len() < MOST_STATES && seen.insert(hasher.hash_one(&next)) {
                from.push((at, Some(act)));
                queue.push_back((from.len() - 1, next));
            }
        }
    }
    println!("{} states: {name}", from.len());
}
