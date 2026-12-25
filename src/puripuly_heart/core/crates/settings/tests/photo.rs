use puripuly_settings::{PhotoState, Settings, load, save};

#[test]
fn photo_use_and_coordinates_stay_in_the_file_only_when_there_are_any() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("settings.json");
    let mut settings = Settings::first_run(None, "id".into());
    save(&path, &settings).unwrap();
    assert!(!std::fs::read_to_string(&path).unwrap().contains("helium"));

    settings.state.photo = PhotoState {
        helium_day: Some("2026-10-05".into()),
        helium_used: 3,
        coordinates: Some("pixel_xyxy".into()),
        coordinates_identity: Some("model".into()),
    };
    save(&path, &settings).unwrap();
    let loaded = load(&path).unwrap();
    assert!(!loaded.migrated);
    assert_eq!(loaded.settings, settings);

    settings.state.photo = PhotoState::default();
    save(&path, &settings).unwrap();
    assert_eq!(load(&path).unwrap().settings, settings);
    assert!(!std::fs::read_to_string(&path).unwrap().contains("helium"));
}
