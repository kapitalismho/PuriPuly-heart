mod world;

use std::collections::HashMap;

use puripuly_signin::chatgpt::{CLIENT_ID, REFRESH_TOKEN};

use world::{World, number};

const SIGN_INS: i64 = 3;
const ROTATIONS: i64 = 2;

#[derive(Clone, Copy, Debug)]
enum Action {
    SignIn,
    NextPart,
    PartFails,
    SignOut { deleted: bool },
    Ask { readable: bool, writable: bool },
    Answer(&'static str, bool, bool),
    OtherProcessRenews,
    Close,
    Age,
    Refuse { current: bool },
    Die { unheard: bool },
}

use Action::*;

const ACTIONS: [Action; 22] = [
    SignIn,
    NextPart,
    PartFails,
    SignOut { deleted: true },
    SignOut { deleted: false },
    Ask {
        readable: true,
        writable: true,
    },
    Ask {
        readable: true,
        writable: false,
    },
    Ask {
        readable: false,
        writable: false,
    },
    Answer("same", true, true),
    Answer("rotated", true, true),
    Answer("rotated", true, false),
    Answer("ended", true, true),
    Answer("ended", false, false),
    Answer("scope", true, true),
    Answer("away", true, true),
    OtherProcessRenews,
    Close,
    Age,
    Refuse { current: true },
    Refuse { current: false },
    Die { unheard: false },
    Die { unheard: true },
];

fn possible(world: &World, action: Action) -> bool {
    let storing = world.storing > 0;
    let renewable = |token: i64| token != 0 && token == world.live && token % 10 < ROTATIONS;
    if world.closing && !matches!(action, Answer(..) | Die { .. }) {
        return false;
    }
    match action {
        SignIn => !storing && world.sign_ins < SIGN_INS,
        NextPart | PartFails => storing,
        Answer("same", ..) => !storing && world.renewing == Some(world.live),
        Answer("rotated", ..) => !storing && world.renewing.is_some_and(renewable),
        OtherProcessRenews => !storing && renewable(number(world.stored.get(REFRESH_TOKEN))),
        Close => !storing,
        Answer(..) => !storing && world.renewing.is_some(),
        Refuse { .. } => !storing && (1..4).contains(&world.session.generation()),
        Age => !storing && world.ages < 2,
        SignOut { .. } | Ask { .. } => !storing && world.session.generation() < 4,
        Die { unheard } => !unheard || world.renewing.is_some_and(renewable),
    }
}

#[test]
fn in_every_order_a_sign_out_stays_and_tokens_fit_their_account() {
    type Key = (Vec<i64>, [bool; 4]);
    let mut seen: HashMap<Key, Vec<World>> = HashMap::new();
    let mut open = vec![(World::new(), false, false, false)];
    let mut count = 0;
    while let Some((world, out, unstored, lost)) = open.pop() {
        for action in ACTIONS {
            if !possible(&world, action) {
                continue;
            }
            let mut next = world.clone();
            let (mut out, mut unstored, mut lost) = (out, unstored, lost);
            let renewing = next.renewing;
            let world_unstored = unstored;
            match action {
                SignIn => next.sign_in(),
                NextPart => {
                    next.next_part();
                    if next.storing == 0 {
                        (out, unstored, lost) = (false, false, false);
                    }
                }
                PartFails => next.part_fails(),
                SignOut { deleted } => {
                    out = deleted || !next.stored.contains_key(REFRESH_TOKEN);
                    next.sign_out(deleted);
                    assert!(next.live == 0 || lost, "the sign-out revokes another token");
                    unstored = false;
                    assert_eq!(next.renewing, None, "a renewal outlives the sign-out");
                    assert!(!next.waiting, "somebody waits after the sign-out");
                }
                Ask { readable, writable } => next.ask(readable, writable),
                Answer(how, readable, writable) => {
                    let waiting = next.waiting;
                    next.answer(how, readable, writable);
                    if how == "rotated" {
                        unstored = !writable;
                        assert!(!waiting || next.told == "token" || world.closing);
                    }
                    lost |= world.closing && unstored;
                }
                OtherProcessRenews => next.other_process_renews(),
                Close => {
                    lost |= unstored && renewing.is_none();
                    next.close();
                }
                Age => next.age(),
                Refuse { current } => next.refuse(current),
                Die { unheard } => {
                    lost |= unheard || unstored || next.storing > 0;
                    next.die(unheard);
                }
            }
            let refresh = number(next.stored.get(REFRESH_TOKEN));
            let client = number(next.stored.get(CLIENT_ID));
            if out {
                assert_eq!(refresh, 0, "stored after the sign-out: {action:?}");
                assert_eq!(next.handed, 0, "handed out after the sign-out: {action:?}");
            }
            unstored &= refresh != next.live;
            if next.live != 0 && next.storing == 0 && !lost {
                assert!(refresh == next.live || unstored, "locked out: {action:?}");
            }
            assert!(next.reported - world.reported <= 1);
            assert!(
                next.reported <= world.reported || !world_unstored,
                "reported again"
            );
            if refresh != 0 {
                assert_eq!(refresh / 10, client, "parts of two accounts: {action:?}");
            }
            if next.handed != 0 {
                assert_eq!(
                    next.handed / 10,
                    client,
                    "a token of another account: {action:?}"
                );
            }
            if next.waiting {
                assert!(next.renewing.is_some(), "waits for nothing: {action:?}");
            }
            if let (Ask { .. }, Some(token), None) = (action, next.renewing, renewing) {
                assert!(token == refresh || unstored, "renews another token");
                assert!(
                    token == next.live || lost || next.live == 0,
                    "renews a spent token"
                );
            }
            let key = (
                vec![
                    refresh,
                    client,
                    next.renewing.unwrap_or(0),
                    next.sign_ins,
                    next.handed,
                    next.live,
                ],
                [next.waiting, out, unstored, lost],
            );
            let bucket = seen.entry(key).or_default();
            if !bucket.contains(&next) {
                bucket.push(next.clone());
                open.push((next, out, unstored, lost));
                count += 1;
            }
        }
    }
    println!("{count} states");
    assert!(count > 5_000, "{count}");
}
