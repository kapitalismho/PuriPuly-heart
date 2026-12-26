use super::model::{input, mark, Step, Turn};
use puripuly_heart_overlay::readings::{CaptionReadings, ReadingSpan};
use std::sync::LazyLock;

fn line(id: &'static str, peer: bool, main: &'static str, secondary: &'static str) -> Turn {
    Turn {
        id,
        main,
        secondary,
        languages: ["ko", "ja"],
        peer,
        lower_slot: false,
        readings: None,
    }
}

fn station(ready: bool) -> Turn {
    static PENDING: LazyLock<CaptionReadings> = LazyLock::new(|| CaptionReadings {
        secondary_reading_eligible: true,
        ..Default::default()
    });
    static READY: LazyLock<CaptionReadings> = LazyLock::new(|| {
        let segments = [
            ("駅前", Some("えきまえ")),
            ("の", None),
            ("時計", Some("とけい")),
            ("の", None),
            ("下", Some("した")),
            ("だよ。", None),
        ];
        let mut end = 0;
        let units = segments.map(|(text, reading)| {
            let start = end;
            end += text.chars().count();
            ReadingSpan {
                start,
                end,
                text: text.into(),
                reading: reading.map(String::from),
                language: reading.map(|_| "ja".into()),
                scheme: reading.map(|_| "furigana".into()),
            }
        });
        CaptionReadings {
            secondary_readings: Some(units.into()),
            ..PENDING.clone()
        }
    });
    Turn {
        readings: Some(if ready { &READY } else { &PENDING }),
        ..line("clock", true, "역 앞 시계 아래야.", "駅前の時計の下だよ。")
    }
}

pub fn steps(case: &str) -> Vec<Step> {
    let meet = line(
        "meet",
        true,
        "오늘은 여기서 단체 사진 찍자.",
        "今日はここで集合写真を撮ろう。",
    );
    let check = line("check", true, "다들 들어왔어?", "みんな入った？");
    let hello = line("hello", false, "나 방금 들어왔어. 다들 어디야?", "");
    let joined = Turn {
        secondary: "今入ったよ。みんなどこ？",
        ..hello
    };
    let which = line("which", false, "파란 지붕 있는 쪽?", "青い屋根の方？");
    let preview = line(
        "route",
        true,
        "응, 개찰구에서 오른쪽으로…",
        "うん、改札を出て右に…",
    );
    let corrected = Turn {
        main:
            "아, 오른쪽이 아니라 왼쪽이야. 횡단보도 건너서 빨간 우체통 바로 옆에 있는 큰 시계 보여?",
        secondary:
            "あ、右じゃなくて左。横断歩道を渡った先の、赤いポストの隣にある大きな時計、見える？",
        ..preview
    };
    let here = line(
        "here",
        false,
        "아, 보인다! 지금 갈게.",
        "あ、見えた！ 今行くね。",
    );
    let wave = line("wave", true, "나 손 흔들고 있어!", "今、手を振ってるよ！");
    let found = line("found", false, "찾았다!", "見つけた！");
    let photo = line(
        "photo",
        true,
        "다 같이 사진 찍을까?",
        "みんなで写真撮ろうか？",
    );
    let camera = line(
        "camera",
        false,
        "좋아. 내가 카메라 꺼낼게.",
        "いいね。カメラ出すよ。",
    );
    let bench = line("bench", true, "벤치에 앉을까?", "ベンチに座ろうか？");
    let wait = line("wait", true, "잠깐!", "ちょっと待って！");
    let left = line("left", true, "조금만 왼쪽!", "もう少し左！");
    let closer = line("closer", true, "더 붙어!", "もっと寄って！");
    let ready = line(
        "ready",
        false,
        "다 들어왔어. 여기 봐!",
        "全員入ったよ。こっち見て！",
    );
    let count = line("count", false, "하나, 둘…", "");
    let smile = Turn {
        main: "하나, 둘… 김치!",
        secondary: "はい、チーズ！",
        ..count
    };
    let laugh = line("laugh", true, "나 눈 감았어 ㅋㅋ", "目つぶっちゃった（笑）");
    let again = line("again", false, "한 번 더 찍자!", "もう一枚撮ろう！");
    let ok = line("ok", true, "이번엔 잘 나왔다!", "今度はきれいに撮れたね！");
    match case.strip_suffix("-costs").unwrap_or(case) {
        "optics" | "optics-large" => {
            let sample = line("self", false, "오늘은 역 앞에서 만나요. AV W/M 1.,!?", "");
            return vec![
                input(0, "meet", &[sample]),
                input(500, "phase", &[joined, station(true)]),
                input(2500, "rule", &[check, photo]),
                input(3300, "fade", &[joined, wave]),
                input(4100, "clear", &[]),
                input(4500, "fresh", &[wave]),
                mark(5050, "idle"),
            ]
        }
        "register" | "register-large" => {
            return vec![
                input(0, "meet", &[meet, check]),
                input(700, "plain", &[joined, wave]),
                input(1400, "fade", &[joined, wave]),
                input(2100, "guides", &[joined, station(true)]),
                input(2800, "rule", &[check, photo]),
                input(3500, "pair", &[joined, wave]),
                input(4200, "clear", &[]),
                input(4480, "fresh", &[wave]),
                mark(4900, "idle"),
            ]
        }
        "density" => {
            return vec![
                input(0, "meet", &[meet, check]),
                input(700, "hello", &[check, hello]),
                input(780, "translation", &[check, joined]),
                input(950, "reply", &[joined, station(false)]),
                input(1000, "furigana", &[joined, station(true)]),
                input(1240, "question", &[station(true), which]),
                input(1320, "preview", &[which, preview]),
                input(1550, "correction", &[which, corrected]),
                input(1770, "answer", &[corrected, here]),
                input(2350, "wave", &[here, wave]),
                input(2640, "found", &[wave, found]),
                input(2730, "interruption", &[found, photo]),
                input(3000, "camera", &[photo, camera]),
                input(3270, "suggestion", &[camera, bench]),
                input(3360, "withdrawal", &[camera]),
                input(3640, "replacement", &[camera, bench]),
                input(3920, "removed", &[camera]),
                input(4000, "rescued", &[camera, wait]),
                input(4280, "burst", &[wait, left]),
                input(4300, "closer", &[left, closer]),
                input(4320, "ready", &[closer, ready]),
                input(4340, "countdown", &[ready, count]),
                input(4620, "growth", &[ready, smile]),
                input(4880, "laughter", &[smile, laugh]),
                input(5140, "retry", &[laugh, again]),
                input(5200, "clear", &[]),
                input(5600, "fresh", &[ok]),
                mark(6200, "idle"),
            ]
        }
        "daily" => {
            let route_end = 8600 + 8000;
            let arrival_end = 11600 + 8000;
            return vec![
                input(0, "meet", &[meet, check]),
                input(2250, "hello", &[check, hello]),
                input(2710, "translation", &[check, joined]),
                input(4300, "reply", &[joined, station(false)]),
                input(4350, "furigana", &[joined, station(true)]),
                input(6300, "question", &[station(true), which]),
                input(7900, "preview", &[which, preview]),
                Step {
                    expires_ms: Some([None, Some(route_end)]),
                    ..input(8600, "correction", &[which, corrected])
                },
                Step {
                    expires_ms: Some([Some(route_end), Some(arrival_end)]),
                    ..input(11600, "answer", &[corrected, here])
                },
                Step {
                    expires_ms: Some([Some(arrival_end), None]),
                    ..input(route_end, "peer-expiry", &[here.lower()])
                },
                input(arrival_end, "quiet", &[]),
                input(20600, "fresh", &[wave]),
                mark(22600, "idle"),
            ];
        }
        "stress" => {
            return vec![
                input(0, "meet", &[meet, check]),
                input(1300, "here", &[here]),
                input(2400, "wave", &[here, wave]),
                input(4050, "found", &[wave, found]),
                input(4140, "interruption", &[found, photo]),
                input(5600, "camera", &[photo, camera]),
                input(7000, "suggestion", &[camera, bench]),
                input(7090, "withdrawal", &[camera]),
                input(8500, "replacement", &[camera, bench]),
                input(9400, "removed", &[camera]),
                input(9480, "rescued", &[camera, wait]),
                input(11000, "burst", &[wait, left]),
                input(11020, "closer", &[left, closer]),
                input(11040, "ready", &[closer, ready]),
                input(11060, "countdown", &[ready, count]),
                input(12500, "growth", &[ready, smile]),
                input(13700, "laughter", &[smile, laugh]),
                input(15100, "retry", &[laugh, again]),
                input(15160, "clear", &[]),
                input(16200, "fresh", &[ok]),
                mark(17900, "idle"),
            ]
        }
        "conversation" => (),
        _ => unreachable!(),
    }
    vec![
        input(0, "meet", &[meet, check]),
        input(2400, "hello", &[hello]),
        input(2960, "translation", &[joined]),
        input(4850, "reply", &[joined, station(false)]),
        input(4900, "furigana", &[joined, station(true)]),
        input(7050, "question", &[station(true), which]),
        input(8950, "preview", &[which, preview]),
        input(9750, "correction", &[which, corrected]),
        input(13500, "answer", &[corrected, here]),
        input(15150, "peer-expiry", &[here.lower()]),
        input(16300, "wave", &[here, wave]),
        input(17950, "found", &[wave, found]),
        input(18040, "interruption", &[found, photo]),
        input(20400, "camera", &[photo, camera]),
        input(22200, "suggestion", &[camera, bench]),
        input(22290, "withdrawal", &[camera]),
        input(23900, "wait", &[camera, wait]),
        input(23920, "left", &[wait, left]),
        input(23940, "closer", &[left, closer]),
        input(23960, "ready", &[closer, ready]),
        input(26500, "countdown", &[ready, count]),
        input(27300, "growth", &[ready, smile]),
        input(28700, "laughter", &[smile, laugh]),
        input(30500, "retry", &[laugh, again]),
        input(30560, "clear", &[]),
        input(33300, "fresh", &[ok]),
        mark(36400, "idle"),
    ]
}

pub fn divider(turns: &[Turn]) -> bool {
    turns.len() == 2 && turns.iter().all(|t| t.peer)
}
