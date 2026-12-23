use std::sync::Arc;

use puripuly_base::{Channel, Time};
use puripuly_messages::renderer::{
    Block as WireBlock, BlockVariant, MAX_NOTICE_CHARACTERS, MAX_SCENE_BYTES, Notice, Publication,
    ReadingSpan, Refresh, RefreshPhase, RefreshTarget, Refreshes, Scene, ToRenderer,
};
use puripuly_messages::{Channel as WireChannel, to_line};

use crate::machine::Frame;
use crate::retry::{Episode, Retry};
use crate::stage::{Block, BlockId, Words};
use crate::status::Guide;

const MAX_NOTICE_MS: u64 = 86_400_000;

pub fn scene(frame: Frame, wall_ms: impl Fn(Time) -> u64) -> Scene {
    Scene {
        number: frame.number,
        calibration: frame.calibration,
        blocks: frame
            .picture
            .blocks
            .into_iter()
            .map(|block| wire_block(block, &wall_ms))
            .collect(),
        refresh: frame.retry.map(refreshes).unwrap_or_default(),
        retirement_frontiers: frame
            .frontiers
            .into_iter()
            .map(|(channel, order)| publication(channel, order))
            .collect(),
        speaker_divider: frame.picture.speaker_divider,
        lower_slot: frame.picture.lower_slot,
    }
}

pub fn scene_line(scene: Scene) -> (String, bool) {
    let line = |scene: &Arc<Scene>| to_line(&ToRenderer::Scene(scene.clone()));
    let guides: Vec<_> = scene
        .blocks
        .iter()
        .map(|block| {
            (
                block.primary_readings.clone(),
                block.secondary_readings.clone(),
            )
        })
        .collect();
    let mut scene = Arc::new(scene);
    for (primary, secondary) in [(true, true), (false, true), (true, false), (false, false)] {
        let changed = Arc::make_mut(&mut scene);
        for (block, (first, second)) in changed.blocks.iter_mut().zip(&guides) {
            block.primary_readings = first.clone().filter(|_| primary);
            block.secondary_readings = second.clone().filter(|_| secondary);
        }
        let line = line(&scene);
        if line.len() <= MAX_SCENE_BYTES {
            return (line, true);
        }
    }
    let empty = Arc::make_mut(&mut scene);
    empty.blocks.clear();
    empty.refresh = Refreshes::default();
    empty.lower_slot = false;
    (line(&scene), false)
}

pub fn notice(text: &str, ttl_ms: u64) -> Option<Notice> {
    if ttl_ms == 0 {
        return None;
    }
    let mut words = text.split_whitespace();
    let mut line = words.next()?.to_owned();
    for word in words {
        line.push(' ');
        line.push_str(word);
    }
    if let Some((end, _)) = line.char_indices().nth(MAX_NOTICE_CHARACTERS - 1)
        && line[end..].chars().nth(1).is_some()
    {
        line.truncate(line[..end].trim_end().len());
        line.push('…');
    }
    Some(Notice {
        text: line,
        ttl_ms: ttl_ms.min(MAX_NOTICE_MS),
    })
}

fn wire_block(block: Block, wall_ms: &impl Fn(Time) -> u64) -> WireBlock {
    let id = identity(block.channel, block.id);
    WireBlock {
        occupant_key: id.clone(),
        id,
        appearance_seq: block.appearance,
        channel: match block.channel {
            Channel::Own => WireChannel::Own,
            Channel::Peer => WireChannel::Peer,
        },
        block_variant: if block.live {
            BlockVariant::ActiveSelf
        } else {
            BlockVariant::Finalized
        },
        primary_language: language(&block.primary),
        secondary_language: language(&block.secondary).filter(|_| block.secondary_enabled),
        secondary_enabled: block.secondary_enabled,
        peer_primary_is_source: block.primary_is_source,
        speaker_style: block.style,
        publication: Some(publication(block.channel, block.order)),
        primary_reading_text: block.primary.read_as,
        primary_reading_eligible: block.primary.guide != Guide::None,
        primary_readings: readings(block.primary.guide),
        secondary_reading_text: block.secondary.read_as,
        secondary_reading_eligible: block.secondary.guide != Guide::None,
        secondary_readings: readings(block.secondary.guide),
        primary_text: block.primary.text,
        secondary_text: block.secondary.text,
        expires_at_ms: block.expires.map(wall_ms),
    }
}

fn language(words: &Words) -> Option<Arc<str>> {
    (!words.text.is_empty() && !words.language.is_empty()).then(|| words.language.clone())
}

fn readings(guide: Guide) -> Option<Arc<[ReadingSpan]>> {
    match guide {
        Guide::Ready(spans) => Some(spans),
        Guide::None | Guide::Pending => None,
    }
}

fn identity(channel: Channel, id: BlockId) -> String {
    let turn = format!("{}:{}", channel.as_str(), id.turn.0);
    match id.part {
        0 => turn,
        part => format!("{turn}:{part}"),
    }
}

fn publication(channel: Channel, order: u64) -> Publication {
    Publication {
        scope: channel.as_str().into(),
        generation: 0,
        order,
        index: 0,
    }
}

fn refreshes(retry: Retry) -> Refreshes {
    let refresh = |generation: u64, target: Option<(String, Episode)>| {
        (generation > 0).then(|| Refresh {
            generation,
            target: target.map(|(id, episode)| RefreshTarget {
                id,
                phase: match episode {
                    Episode::Stream => RefreshPhase::Stream,
                    Episode::Final => RefreshPhase::Final,
                },
                episode: generation,
            }),
        })
    };
    Refreshes {
        own: refresh(
            retry.own,
            retry
                .own_scene
                .map(|episode| ("scene:self".to_owned(), episode)),
        ),
        peer: refresh(
            retry.peer,
            retry
                .peer_block
                .map(|(id, episode)| (identity(Channel::Peer, id), episode)),
        ),
    }
}

#[cfg(test)]
mod tests {
    use puripuly_base::TurnId;
    use puripuly_messages::renderer::SpeakerStyle;
    use serde_json::{Value, json};

    use super::*;
    use crate::stage::Picture;

    fn words(text: &str, language: &str, guide: &str) -> Words {
        let span = |guide: &str| ReadingSpan {
            start: 0,
            end: 1,
            text: "字".into(),
            reading: Some(guide.into()),
            language: Some("ja".into()),
            scheme: None,
        };
        let guide = if guide.is_empty() {
            Guide::None
        } else {
            Guide::Ready([span(guide)].into())
        };
        Words {
            text: text.into(),
            language: language.into(),
            guide,
            read_as: None,
        }
    }

    fn frame(primary: Words, secondary: Words) -> Frame {
        let block = |id, channel, primary: &Words, secondary: &Words| Block {
            id: BlockId {
                turn: TurnId(id),
                part: 0,
            },
            channel,
            order: id,
            appearance: id,
            live: false,
            early: false,
            primary: primary.clone(),
            secondary: secondary.clone(),
            secondary_enabled: true,
            primary_is_source: false,
            style: (channel == Channel::Peer).then_some(SpeakerStyle::Cyan),
            expires: Some(Time(8_000)),
        };
        let blocks = vec![
            block(1, Channel::Own, &primary, &secondary),
            block(2, Channel::Peer, &secondary, &primary),
        ];
        Frame {
            number: 7,
            picture: Picture {
                blocks,
                lower_slot: false,
                speaker_divider: false,
            },
            retry: Some(Retry {
                own: 3,
                own_scene: Some(Episode::Final),
                peer: 1,
                peer_block: None,
            }),
            calibration: Default::default(),
            frontiers: vec![(Channel::Own, 0)],
        }
    }

    fn sent(primary: Words, secondary: Words) -> (Value, bool) {
        let scene = scene(frame(primary, secondary), |at| 1_000_000 + at.0);
        let (line, fits) = scene_line(scene);
        assert!(line.len() <= MAX_SCENE_BYTES);
        (serde_json::from_str(&line).unwrap(), fits)
    }

    #[test]
    fn a_scene_carries_everything_the_renderer_needs() {
        let (scene, fits) = sent(words("한국어", "ko", "あ"), words("日本語", "ja", ""));
        assert!(fits);
        assert_eq!(
            (&scene["type"], &scene["number"]),
            (&json!("scene"), &json!(7))
        );
        assert_eq!(
            scene["refresh"],
            json!({
                "self": {"generation": 3, "target": {"id": "scene:self", "phase": "final", "episode": 3}},
                "peer": {"generation": 1},
            })
        );
        let publication = json!({"scope": "self", "generation": 0, "order": 1, "index": 0});
        assert_eq!(
            scene["blocks"][0],
            json!({
                "id": "self:1", "occupant_key": "self:1", "appearance_seq": 1, "channel": "self",
                "block_variant": "finalized", "primary_text": "한국어", "secondary_text": "日本語",
                "secondary_enabled": true, "primary_language": "ko", "secondary_language": "ja",
                "publication": publication, "primary_reading_eligible": true,
                "primary_readings": [{"start": 0, "end": 1, "text": "字", "reading": "あ", "language": "ja"}],
                "expires_at_ms": 1_008_000,
            })
        );
        assert_eq!(scene["blocks"][1]["speaker_style"], "cyan");
    }

    #[test]
    fn a_scene_too_large_for_its_guides_loses_them_before_it_is_refused() {
        let guides = |scene: &Value| {
            let has = |name: &str| scene["blocks"][0].get(name).is_some();
            (has("primary_readings"), has("secondary_readings"))
        };
        let small = "あ";
        let large = "あ".repeat(200_000);
        let (scene, fits) = sent(words("a", "ja", small), words("b", "ja", small));
        assert_eq!((guides(&scene), fits), ((true, true), true));
        let (scene, fits) = sent(words("a", "ja", &large), words("b", "ja", ""));
        assert_eq!((guides(&scene), fits), ((false, false), true));
        assert_eq!(scene["blocks"][0]["primary_reading_eligible"], true);
        let (scene, fits) = sent(words(&large, "ja", ""), words("b", "ja", ""));
        assert_eq!(
            (&scene["blocks"], &scene["number"], fits),
            (&json!([]), &json!(7), false)
        );
    }

    #[test]
    fn a_notice_is_one_short_line() {
        assert_eq!(notice(" \n", 5), None);
        assert_eq!(notice("a", 0), None);
        assert_eq!(
            notice(" a \n b ", 1),
            Some(Notice {
                text: "a b".into(),
                ttl_ms: 1
            })
        );
        let fits = "가".repeat(160);
        assert_eq!(
            notice(&fits, u64::MAX),
            Some(Notice {
                text: fits.clone(),
                ttl_ms: 86_400_000
            })
        );
        assert_eq!(
            notice(&(fits + "가"), 9).unwrap().text,
            "가".repeat(159) + "…"
        );
        let gap = "가".repeat(158) + " 나다";
        assert_eq!(notice(&gap, 9).unwrap().text, "가".repeat(158) + "…");
    }
}
