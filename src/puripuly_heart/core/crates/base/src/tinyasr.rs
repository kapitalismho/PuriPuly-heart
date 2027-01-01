#[derive(Clone, Copy, Debug)]
pub struct Info {
    pub id: &'static str,
    pub file: &'static str,
    pub remote: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
    pub name: &'static str,
    pub languages: &'static [&'static str],
}

macro_rules! packs {
    ($($variant:ident, $slug:literal, $name:literal, $languages:expr, $size:literal, $sha:literal;)*) => {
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
                        languages: $languages,
                    },)*
                }
            }
        }
    };
}

packs! {
    Ko, "ko", "한국어 (ko)", &["ko"],
        37_771_646, "90628502ceb88b0d06f7d47a0d01f2a2c5be7ff5df940050c8a58837396a24f0";
    IdMs, "id-ms", "ID / MS", &["id", "ms"],
        31_307_736, "5f4dc3a9a59b4ffbac3dfcef3cbd487c1859cb3967f38c1400e7a85230ae7eac";
    ThLo, "th-lo", "TH", &["th"],
        36_804_870, "0293cfe94a3a344c308365e348570427d6436f7bcc737da961d69eedc4c2b7d8";
    Vi, "vi", "VI", &["vi"],
        36_794_068, "57435cb0ccc03aabd571b15fe550dcb5474f7abc75d4e7f541aaa7d5cf6d25fe";
}

pub fn resolve(language: &str) -> Option<(Pack, &'static str)> {
    let code = language.trim().split(['-', '_']).next()?;
    Pack::ALL.iter().find_map(|&pack| {
        let lang = pack
            .info()
            .languages
            .iter()
            .find(|lang| lang.eq_ignore_ascii_case(code))?;
        Some((pack, *lang))
    })
}
