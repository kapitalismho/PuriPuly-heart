use serde_json::json;

use puripuly_heart_overlay::{
    OverlayPresentationBlock, OverlayPresentationBlockVariant, OverlayPresentationCalibration,
    OverlayPresentationSnapshot, OverlayState,
};

fn block(
    id: &str,
    channel: &str,
    primary_text: &str,
    secondary_text: &str,
    secondary_enabled: bool,
) -> OverlayPresentationBlock {
    OverlayPresentationBlock {
        id: id.to_string(),
        occupant_key: id.to_string(),
        appearance_seq: 1,
        channel: channel.to_string(),
        block_variant: OverlayPresentationBlockVariant::Finalized,
        primary_text: primary_text.to_string(),
        secondary_text: secondary_text.to_string(),
        secondary_enabled,
        primary_language: None,
        secondary_language: None,
        update_id: None,
        origin_wall_clock_ms: None,
        session_scope: None,
        ..Default::default()
    }
}

fn slot_block(
    id: &str,
    occupant_key: &str,
    appearance_seq: u64,
    channel: &str,
    primary_text: &str,
    secondary_text: &str,
    secondary_enabled: bool,
) -> OverlayPresentationBlock {
    OverlayPresentationBlock {
        id: id.to_string(),
        occupant_key: occupant_key.to_string(),
        appearance_seq,
        channel: channel.to_string(),
        block_variant: OverlayPresentationBlockVariant::Finalized,
        primary_text: primary_text.to_string(),
        secondary_text: secondary_text.to_string(),
        secondary_enabled,
        primary_language: None,
        secondary_language: None,
        update_id: None,
        origin_wall_clock_ms: None,
        session_scope: None,
        ..Default::default()
    }
}

#[test]
fn peer_reading_text_preserves_nonbreak_source_and_isolates_invalid_primary_metadata() {
    let ordinary = "東\r\n京\n駅";
    let secondary = json!([{"start":0,"end":1,"text":"駅","reading":"えき","language":"ja","scheme":"furigana"}]);
    let payload = json!({"revision":1,"blocks":[{
        "id":"p","occupant_key":"p","appearance_seq":1,"channel":"peer","block_variant":"finalized",
        "primary_text":ordinary,"primary_reading_text":"東京\r駅\n","primary_reading_eligible":true,
        "primary_readings":[{"start":0,"end":2,"text":"東京","reading":"とうきょう","language":"ja","scheme":"furigana"},
            {"start":2,"end":5,"text":"\r駅\n"}],"secondary_text":"駅","secondary_readings":secondary
    }]});
    let decode = |value| {
        serde_json::from_value::<OverlayPresentationSnapshot>(value)
            .unwrap()
            .blocks
            .remove(0)
    };
    let good = decode(payload.clone());
    assert_eq!(
        good.readings.primary_reading_text.as_deref(),
        Some("東京\r駅\n")
    );
    assert_eq!(
        good.readings.primary_readings.as_ref().unwrap()[0]
            .reading
            .as_deref(),
        Some("とうきょう")
    );
    for (field, value) in [
        ("primary_reading_text", json!("")),
        ("primary_reading_text", json!(true)),
        ("primary_reading_text", json!("東 駅")),
        ("primary_reading_text", json!("東京駅\n\n")),
        ("primary_reading_text", json!("\n東京駅")),
        ("primary_reading_text", json!("東京\u{2028}駅")),
        (
            "primary_readings",
            json!([{"start":0,"end":5,"text":ordinary}]),
        ),
        ("primary_readings", json!(true)),
        ("channel", json!("self")),
        ("block_variant", json!("active_peer")),
    ] {
        let mut invalid = payload.clone();
        invalid["blocks"][0][field] = value;
        let block = decode(invalid);
        assert_eq!(block.primary_text, ordinary);
        assert!(
            block.readings.primary_reading_text.is_none()
                && block.readings.primary_readings.is_none()
        );
        assert!(!block.readings.primary_reading_eligible);
        assert_eq!(
            block.readings.secondary_readings,
            good.readings.secondary_readings
        );
    }
}

#[test]
fn secondary_reading_text_preserves_projected_source_and_rejects_extra_hard_breaks() {
    let source = "같이\n학교";
    let payload = json!({"revision":1,"blocks":[{
        "id":"p","occupant_key":"p","appearance_seq":1,"channel":"peer","block_variant":"finalized",
        "primary_text":"駅","primary_readings":[{"start":0,"end":1,"text":"駅","reading":"えき","language":"ja","scheme":"furigana"}],
        "secondary_text":source,"secondary_enabled":true,"secondary_reading_eligible":true,
        "secondary_reading_text":"같이\r\n학교","secondary_readings":[
            {"start":0,"end":2,"text":"같이","reading":"gachi","language":"ko","scheme":"rr"},
            {"start":2,"end":4,"text":"\r\n"},{"start":4,"end":6,"text":"학교","reading":"hakgyo","language":"ko","scheme":"rr"}
        ]
    }]});
    let decode = |value| {
        serde_json::from_value::<OverlayPresentationSnapshot>(value)
            .unwrap()
            .blocks
            .remove(0)
    };
    let good = decode(payload.clone());
    assert_eq!(
        good.readings.secondary_reading_text.as_deref(),
        Some("같이\r\n학교")
    );
    assert_eq!(
        serde_json::to_value(&good).unwrap()["secondary_readings"],
        payload["blocks"][0]["secondary_readings"]
    );
    for (field, value) in [
        ("secondary_reading_text", json!(true)),
        ("secondary_reading_text", json!("")),
        ("secondary_reading_text", json!("같이학원")),
        ("secondary_reading_text", json!("같이\r\r\n학교")),
        (
            "secondary_readings",
            json!([{"start":0,"end":5,"text":source}]),
        ),
        ("secondary_readings", json!(false)),
        ("channel", json!("self")),
        ("block_variant", json!("active_peer")),
    ] {
        let mut invalid = payload.clone();
        invalid["blocks"][0][field] = value;
        let block = decode(invalid);
        assert_eq!(block.secondary_text, source);
        assert!(block.readings.secondary_reading_text.is_none());
        assert!(block.readings.secondary_readings.is_none());
        assert!(!block.readings.secondary_reading_eligible);
        assert_eq!(
            block.readings.primary_readings,
            good.readings.primary_readings
        );
    }
}

#[test]
fn reading_snapshots_keep_exact_graphemes_and_drop_only_the_invalid_annotation() {
    let primary = "東京👩‍💻한";
    let japanese = json!([
        {"start":0,"end":2,"text":"東京","reading":"とうきょう","language":"ja","scheme":"furigana"},
        {"start":2,"end":8,"text":"👩‍💻한"}
    ]);
    let korean =
        json!([{"start":0,"end":2,"text":"같이","reading":"gachi","language":"ko","scheme":"rr"}]);
    let mut payload = json!({"revision":1,"blocks":[{
        "id":"p","occupant_key":"p","appearance_seq":0,"channel":"peer","block_variant":"finalized",
        "primary_text":primary,"secondary_text":"같이","secondary_readings":korean
    }]});
    let decode = |value| serde_json::from_value::<OverlayPresentationSnapshot>(value).unwrap();
    let mut state = OverlayState::default();
    let original = decode(payload.clone());
    assert!(state.apply_snapshot(&original));
    let slot_order = state.scene().slots()[0].as_ref().unwrap().slot_entry_order;
    payload["revision"] = json!(2);
    payload["blocks"][0]["primary_readings"] = japanese.clone();
    let annotated = decode(payload.clone());
    assert!(state.apply_snapshot(&annotated));
    let slot = state.scene().slots()[0].as_ref().unwrap();
    assert_eq!(slot.slot_entry_order, slot_order);
    assert_eq!(
        slot.readings.primary_readings.as_ref().unwrap()[0]
            .reading
            .as_deref(),
        Some("とうきょう")
    );
    assert_eq!(
        serde_json::to_value(annotated).unwrap()["blocks"][0]["primary_readings"],
        japanese
    );
    for invalid in [
        json!(false),
        json!([]),
        json!([{"start":false,"end":8,"text":primary}]),
        json!([{"start":0,"end":9,"text":primary}]),
        json!([{"start":0,"end":2,"text":"北京"},{"start":2,"end":8,"text":"👩‍💻한"}]),
        json!([{"start":0,"end":3,"text":"東京👩"},{"start":3,"end":8,"text":"‍💻한"}]),
        json!([{"start":0,"end":8,"text":primary,"reading":"とうきょう","language":"ja","scheme":"rr"}]),
        json!([{"start":0,"end":8,"text":primary,"reading":"-nǚ","language":"zh","scheme":"pinyin"}]),
    ] {
        payload["blocks"][0]["primary_readings"] = invalid;
        payload["blocks"][0]["primary_reading_eligible"] = json!("invalid");
        let block = decode(payload.clone()).blocks.remove(0);
        assert!(block.readings.primary_readings.is_none());
        assert!(!block.readings.primary_reading_eligible);
        assert_eq!(block.primary_text, primary);
        assert_eq!(
            block.readings.secondary_readings.unwrap()[0]
                .reading
                .as_deref(),
            Some("gachi")
        );
    }
    payload["blocks"][0]["primary_text"] = json!("女儿 西安");
    payload["blocks"][0]["primary_readings"] = json!([
        {"start":0,"end":5,"text":"女儿 西安","reading":"nǚ ér xī'ān","language":"zh","scheme":"pinyin"}
    ]);
    assert!(decode(payload).blocks[0]
        .readings
        .primary_readings
        .is_some());
}

#[test]
fn overlay_state_preserves_snapshot_slot_correlation_observability_metadata() {
    let snapshot: OverlayPresentationSnapshot = serde_json::from_value(json!({
        "revision": 7,
        "calibration": OverlayPresentationCalibration::default(),
        "blocks": [
            {
                "id": "self:1",
                "occupant_key": "self:1",
                "appearance_seq": 1,
                "channel": "self",
                "block_variant": "finalized",
                "primary_text": "hello",
                "secondary_text": "",
                "secondary_enabled": true,
                "update_id": "upd-self-1",
                "origin_wall_clock_ms": 1712345678901u64,
                "session_scope": "session:self"
            }
        ]
    }))
    .unwrap();
    let mut state = OverlayState::default();

    assert!(state.apply_snapshot(&snapshot));

    let persisted = serde_json::to_value(state.snapshot()).unwrap();
    assert_eq!(persisted["blocks"][0]["update_id"], "upd-self-1");
    assert_eq!(
        persisted["blocks"][0]["origin_wall_clock_ms"],
        1712345678901u64
    );
    assert_eq!(persisted["blocks"][0]["session_scope"], "session:self");
}

#[test]
fn overlay_state_deserializes_active_peer_variant() {
    let snapshot: OverlayPresentationSnapshot = serde_json::from_value(json!({
        "revision": 1,
        "calibration": OverlayPresentationCalibration::default(),
        "blocks": [{
            "id": "peer:turn-1",
            "occupant_key": "peer:turn-1",
            "appearance_seq": 1,
            "channel": "peer",
            "block_variant": "active_peer",
            "primary_text": "",
            "secondary_text": "Can you hear me?",
            "secondary_enabled": true
        }]
    }))
    .unwrap();

    assert_eq!(
        snapshot.blocks[0].block_variant,
        OverlayPresentationBlockVariant::ActivePeer
    );
    assert_eq!(snapshot.blocks[0].primary_text, "");
    assert_eq!(snapshot.blocks[0].secondary_text, "Can you hear me?");
    assert!(snapshot.blocks[0].secondary_enabled);

    let legacy: OverlayPresentationSnapshot = serde_json::from_value(json!({
        "revision": 1,
        "calibration": OverlayPresentationCalibration::default(),
        "blocks": [{
            "id": "self:legacy",
            "occupant_key": "self:legacy",
            "appearance_seq": 1,
            "channel": "self",
            "block_variant": "finalized",
            "primary_text": "hello",
            "secondary_text": "",
            "secondary_enabled": true
        }]
    }))
    .unwrap();

    assert_eq!(legacy.blocks[0].primary_language, None);
    assert_eq!(legacy.blocks[0].secondary_language, None);
}

#[test]
fn overlay_state_only_accepts_newer_revisions() {
    let mut state = OverlayState::default();

    assert!(state.apply_snapshot(&OverlayPresentationSnapshot {
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        revision: 4,
        calibration: OverlayPresentationCalibration::default(),
        blocks: vec![block("self:4", "self", "keep", "", true)],
        speaker_divider: false,
        lower_slot: false,
    }));

    for (revision, id, text) in [(2, "peer:2", "stale"), (4, "peer:4", "ignore")] {
        assert!(
            !state.apply_snapshot(&OverlayPresentationSnapshot {
                revision,
                blocks: vec![block(id, "peer", text, "", true)],
                ..Default::default()
            }),
            "revision {revision} must not replace revision 4"
        );
        assert_eq!(state.snapshot().revision, 4, "incoming revision {revision}");
        assert_eq!(
            state.blocks()[0].id,
            "self:4",
            "incoming revision {revision}"
        );
        assert_eq!(
            state.blocks()[0].primary_text,
            "keep",
            "incoming revision {revision}"
        );
    }

    assert!(state.apply_snapshot(&OverlayPresentationSnapshot {
        revision: 5,
        blocks: vec![block("peer:5", "peer", "next", "", true)],
        ..Default::default()
    }));
    assert_eq!(state.snapshot().revision, 5);
    assert_eq!(state.blocks()[0].id, "peer:5");
    assert_eq!(state.blocks()[0].primary_text, "next");
}

#[test]
fn overlay_state_promotes_active_peer_matching_occupant_key_without_reassigning_slot() {
    let mut state = OverlayState::default();

    assert!(state.apply_snapshot(&OverlayPresentationSnapshot {
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        revision: 1,
        calibration: OverlayPresentationCalibration::default(),
        blocks: vec![OverlayPresentationBlock {
            id: "peer:active".into(),
            occupant_key: "peer:turn-1".into(),
            appearance_seq: 1,
            channel: "peer".into(),
            block_variant: OverlayPresentationBlockVariant::ActivePeer,
            primary_text: "Can you hear me?".into(),
            secondary_text: String::new(),
            secondary_enabled: false,
            primary_language: None,
            secondary_language: None,
            update_id: None,
            origin_wall_clock_ms: None,
            session_scope: None,
            ..Default::default()
        }],
        speaker_divider: false,
        lower_slot: false,
    }));
    let original_slot = state.scene().slots()[0].as_ref().unwrap().slot_index;
    let original_entry_order = state.scene().slots()[0].as_ref().unwrap().slot_entry_order;

    assert!(state.apply_snapshot(&OverlayPresentationSnapshot {
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        revision: 2,
        calibration: OverlayPresentationCalibration::default(),
        blocks: vec![OverlayPresentationBlock {
            id: "peer:turn-1".into(),
            occupant_key: "peer:turn-1".into(),
            appearance_seq: 1,
            channel: "peer".into(),
            block_variant: OverlayPresentationBlockVariant::Finalized,
            primary_text: "들려?".into(),
            secondary_text: "Can you hear me?".into(),
            secondary_enabled: true,
            primary_language: None,
            secondary_language: None,
            update_id: None,
            origin_wall_clock_ms: None,
            session_scope: None,
            ..Default::default()
        }],
        speaker_divider: false,
        lower_slot: false,
    }));

    let slot = state.scene().slots()[0].as_ref().unwrap();
    assert_eq!(slot.slot_index, original_slot);
    assert_eq!(slot.slot_entry_order, original_entry_order);
    assert_eq!(slot.occupant_key, "peer:turn-1");
    assert_eq!(slot.id, "peer:turn-1");
    assert_eq!(
        slot.block_variant,
        OverlayPresentationBlockVariant::Finalized
    );
}

#[test]
fn overlay_state_places_new_self_below_peer_without_hiding_it() {
    let mut state = OverlayState::default();

    assert!(state.apply_snapshot(&OverlayPresentationSnapshot {
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        revision: 1,
        calibration: OverlayPresentationCalibration::default(),
        blocks: vec![
            slot_block("self:1", "self:1", 1, "self", "one", "", true),
            slot_block("peer:2", "peer:2", 2, "peer", "two", "", true),
        ],
        speaker_divider: false,
        lower_slot: false,
    }));

    assert!(state.apply_snapshot(&OverlayPresentationSnapshot {
        revision: 2,
        calibration: OverlayPresentationCalibration::default(),
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        blocks: vec![slot_block("peer:2", "peer:2", 2, "peer", "two", "", true)],
        speaker_divider: false,
        lower_slot: true,
    }));
    assert_eq!(state.scene().slots()[1].as_ref().unwrap().id, "peer:2");

    assert!(state.apply_snapshot(&OverlayPresentationSnapshot {
        native_fresh_render_generations: None,
        semantic_retirement_frontiers: Vec::new(),
        revision: 3,
        calibration: OverlayPresentationCalibration::default(),
        blocks: vec![
            slot_block("self:3", "self:3", 3, "self", "three", "", true),
            slot_block("peer:2", "peer:2", 2, "peer", "two", "", true),
        ],
        speaker_divider: false,
        lower_slot: false,
    }));

    assert_eq!(
        state
            .scene()
            .slots()
            .iter()
            .map(|slot| slot.as_ref().map(|slot| slot.id.clone()))
            .collect::<Vec<_>>(),
        vec![Some("peer:2".to_string()), Some("self:3".to_string())]
    );
}

#[test]
fn peer_captions_start_at_the_top_and_promote_only_when_full() {
    let mut state = OverlayState::default();
    let first = slot_block("peer:1", "peer:1", 1, "peer", "first page", "", true);
    let second = slot_block("peer:2", "peer:2", 2, "peer", "second", "", true);
    let third = slot_block("peer:3", "peer:3", 3, "peer", "third", "", true);
    assert!(state.apply_snapshot(&OverlayPresentationSnapshot {
        revision: 1,
        blocks: vec![first.clone()],
        ..Default::default()
    }));
    assert!(state.scene().slots()[1].is_none());
    let occurrence = state.scene().slots()[0].as_ref().unwrap().slot_entry_order;
    assert!(state.apply_snapshot(&OverlayPresentationSnapshot {
        revision: 2,
        blocks: vec![first, second.clone()],
        ..Default::default()
    }));
    let upper = state.scene().slots()[0].as_ref().unwrap();
    assert_eq!(upper.id, "peer:1");
    assert_eq!(upper.slot_entry_order, occurrence);
    assert_eq!(state.scene().slots()[1].as_ref().unwrap().id, "peer:2");
    assert!(state.apply_snapshot(&OverlayPresentationSnapshot {
        revision: 3,
        blocks: vec![second.clone(), third.clone()],
        ..Default::default()
    }));
    assert_eq!(state.scene().slots()[0].as_ref().unwrap().id, "peer:2");
    assert_eq!(state.scene().slots()[1].as_ref().unwrap().id, "peer:3");
    assert!(state.apply_snapshot(&OverlayPresentationSnapshot {
        revision: 4,
        blocks: vec![
            OverlayPresentationBlock {
                primary_text: "second page".into(),
                ..second
            },
            third
        ],
        ..Default::default()
    }));
    assert_eq!(
        state.scene().slots()[0].as_ref().unwrap().primary_text,
        "second page"
    );
    assert_eq!(state.scene().slots()[1].as_ref().unwrap().id, "peer:3");
}

#[test]
fn eligible_upper_keeps_ordinary_neighbor_anchor_and_late_readings_keep_both_slots() {
    let mut state = OverlayState::default();
    let mut scene = json!({"revision":1,"blocks":[
        {"id":"upper","occupant_key":"upper","appearance_seq":1,"channel":"peer","block_variant":"finalized","primary_text":"学校","primary_language":"ja"},
        {"id":"lower","occupant_key":"lower","appearance_seq":2,"channel":"self","block_variant":"finalized","primary_text":"Meet me here."}
    ]});
    let slots = |s: &OverlayState| {
        s.scene().slots().each_ref().map(|slot| {
            let slot = slot.as_ref().unwrap();
            (slot.anchor_top_px, slot.slot_index, slot.slot_entry_order)
        })
    };
    state.apply_snapshot(&serde_json::from_value(scene.clone()).unwrap());
    let ordinary = slots(&state);
    scene["revision"] = 2.into();
    scene["blocks"][0]["primary_reading_eligible"] = true.into();
    state.apply_snapshot(&serde_json::from_value(scene.clone()).unwrap());
    let pending = slots(&state);
    assert_ne!(pending[0].0, ordinary[0].0);
    assert_eq!(pending[1], ordinary[1]);
    scene["revision"] = 3.into();
    scene["blocks"][0]["primary_readings"] = json!([{"start":0,"end":2,"text":"学校","reading":"がっこう","scheme":"furigana","language":"ja"}]);
    state.apply_snapshot(&serde_json::from_value(scene).unwrap());
    assert_eq!(slots(&state), pending);
    assert_eq!(
        state.scene().slots()[0]
            .as_ref()
            .unwrap()
            .readings
            .primary_readings
            .as_ref()
            .unwrap()[0]
            .reading
            .as_deref(),
        Some("がっこう")
    );
}
