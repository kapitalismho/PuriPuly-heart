#[derive(Clone, Copy, Debug)]
pub struct Info {
    pub id: &'static str,
    pub file: &'static str,
    pub remote: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub languages: &'static [&'static str],
}

macro_rules! packs {
    ($($variant:ident, $slug:literal, $name:literal, $key:literal, $languages:expr, $size:literal, $sha:literal;)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub enum Pack { $($variant,)* }

        impl Pack {
            pub const ALL: &'static [Self] = &[$(Self::$variant,)*];

            pub const fn info(self) -> &'static Info {
                match self {
                    $(Self::$variant => &Info {
                        id: concat!("tinyasr-", $slug),
                        file: concat!($slug, ".tzf.gz"),
                        remote: concat!("models/", $slug, ".tzf.gz"),
                        bytes: $size,
                        sha256: $sha,
                        name: concat!("TinyASR · ", $name),
                        description: $key,
                        languages: $languages,
                    },)*
                }
            }
        }
    };
}

packs! {
    Zh, "zh", "中文 (zh)", "tinyasr_zh", &["zh-Hans", "zh-Hant"],
        37_248_428, "533cd1ccf30fc6f4e0308dfa81f80f0323bacc51a927c1850a24e7a8e176bb59";
    EnEsItPt, "en-es-it-pt", "EN / ES / IT / PT", "tinyasr_en_es_it_pt", &["en", "es", "it", "pt"],
        32_201_841, "7f2dcfcf16abd076769291aff538afa48ae08697c1ec69b90c7b9896f28b2e20";
    Ja, "ja", "日本語 (ja)", "tinyasr_ja", &["ja"],
        38_764_152, "a45ae9ceefd835f445129186d305162ee40a2c7603b2c8bd762e4a51cbb303d7";
    Ko, "ko", "한국어 (ko)", "tinyasr_ko", &["ko"],
        37_771_646, "90628502ceb88b0d06f7d47a0d01f2a2c5be7ff5df940050c8a58837396a24f0";
    FrDe, "fr-de", "FR / DE", "tinyasr_fr_de", &["fr", "de"],
        32_274_593, "bad824503ae2250abab9004e36e863746e540209e01200a2294314e185a6b226";
    EnRuUk, "en-ru-uk", "RU / UK", "tinyasr_en_ru_uk", &["ru", "uk"],
        33_400_935, "5215d4e6c90b9c119f1267862d83833ba5b6ea9c28c5df4ebefe4265e26f2f53";
    NlSvNoDaIsAf, "nl-sv-no-da-is-af", "NL / SV / NO / DA", "tinyasr_nl_sv_no_da_is_af", &["nl", "sv", "no", "da"],
        38_278_216, "f3953e13b986071c11fc333ae6d9ca973fc0a67e9364fb5203e4ac7082e8d234";
    PlCsSk, "pl-cs-sk", "PL / CS / SK", "tinyasr_pl_cs_sk", &["pl", "cs", "sk"],
        31_813_763, "66ecf9a7b787e9dc77e8b1eb56357e38f309101ea8c531825b34961f8da891fd";
    HuFiEt, "hu-fi-et", "HU / FI / ET", "tinyasr_hu_fi_et", &["hu", "fi", "et"],
        37_774_766, "1a9748a89206e1dd0d34111d36e9c26e6ce81118da9258287601adcaaebca353";
    IdMs, "id-ms", "ID / MS", "tinyasr_id_ms", &["id", "ms"],
        31_307_736, "5f4dc3a9a59b4ffbac3dfcef3cbd487c1859cb3967f38c1400e7a85230ae7eac";
    LtLv, "lt-lv", "LT / LV", "tinyasr_lt_lv", &["lt", "lv"],
        36_807_639, "908d833e27a77289c20ff114b9567e45836d33eb7b79af037df649906b7d6991";
    Ar, "ar", "AR", "tinyasr_ar", &["ar"],
        31_288_180, "ab77dcb6a17fd2b4b0d0ecf1534f6b1147ab28dbabcd6e5a4c4340bdd5eeb4e3";
    BgSrHrBsSlMk, "bg-sr-hr-bs-sl-mk", "BG", "tinyasr_bg_sr_hr_bs_sl_mk", &["bg"],
        36_792_910, "5a0818f88129b4ca15a6e5684901329a056661d9b8b8025d69ac8bb242d9d189";
    El, "el", "EL", "tinyasr_el", &["el"],
        35_845_004, "d3f8672c1908d2bcc34c92ee33b32ea89deea0c0e94559b923d5b4a7f3cc2361";
    HiMrUr, "hi-mr-ur", "HI", "tinyasr_hi_mr_ur", &["hi"],
        31_845_582, "e3e961db0dfb0fc7508b70015280a1e7aae97d5a458840ca08b7d475e59a94ed";
    RoSq, "ro-sq", "RO", "tinyasr_ro_sq", &["ro"],
        36_809_390, "3ded1e7a2330cf38ebabbf1521d90f91ab6f3c32fbf01be009910fc190546d91";
    ThLo, "th-lo", "TH", "tinyasr_th_lo", &["th"],
        36_804_870, "0293cfe94a3a344c308365e348570427d6436f7bcc737da961d69eedc4c2b7d8";
    TrAz, "tr-az", "TR", "tinyasr_tr_az", &["tr"],
        31_313_496, "8c24de3262e4615cb0734a32be7ebf9e48eaddf60d9a9bfd4f95d16bb0691a78";
    Vi, "vi", "VI", "tinyasr_vi", &["vi"],
        36_794_068, "57435cb0ccc03aabd571b15fe550dcb5474f7abc75d4e7f541aaa7d5cf6d25fe";
}

pub fn resolve(language: &str) -> Option<(Pack, &'static str)> {
    let mut parts = language.trim().split(['-', '_']);
    let base = parts.next()?;
    let code = if base.eq_ignore_ascii_case("zh") {
        if parts.any(|tag| {
            ["Hant", "TW", "HK", "MO"]
                .iter()
                .any(|v| tag.eq_ignore_ascii_case(v))
        }) {
            "zh-Hant"
        } else {
            "zh-Hans"
        }
    } else if base.eq_ignore_ascii_case("nb") {
        "no"
    } else {
        base
    };
    Pack::ALL.iter().find_map(|&pack| {
        let lang = pack
            .info()
            .languages
            .iter()
            .find(|lang| lang.eq_ignore_ascii_case(code))?;
        Some((pack, *lang))
    })
}
