# Noto Sans Medium TTF provenance

The native overlay bundles these unmodified static Medium fonts for captions and photo translation. The source files are in `src/puripuly_heart/data/fonts/`; the native installer ships them in `app/puripuly_heart/data/fonts/` alongside `NotoSansCJK-Medium.ttc`.

## Artifacts

The download links pin the exact unhinted TTFs in `notofonts/notofonts.github.io`. The release tags below refer to the individual upstream font projects.

| File (pinned download) | Upstream release tag | Font version | Bytes | SHA256 |
| --- | --- | --- | ---: | --- |
| [NotoSans-Medium.ttf](https://raw.githubusercontent.com/notofonts/notofonts.github.io/28b15b4b43b7bed62b5cf6e6b0b5ff5846270535/fonts/NotoSans/unhinted/ttf/NotoSans-Medium.ttf) | [NotoSans-v2.015](https://github.com/notofonts/latin-greek-cyrillic/releases/tag/NotoSans-v2.015) | 2.015 | 431,176 | `220e74546aee1b9a17cd50025dd917a064d0224e653f562287446c2328e4160b` |
| [NotoSansArabic-Medium.ttf](https://raw.githubusercontent.com/notofonts/notofonts.github.io/4dba672c5e3c703bc97966db0f39995bc5d43b5f/fonts/NotoSansArabic/unhinted/ttf/NotoSansArabic-Medium.ttf) | [NotoSansArabic-v2.013](https://github.com/notofonts/arabic/releases/tag/NotoSansArabic-v2.013) | 2.013 | 142,328 | `a66dfdfd2fd345d500a8f169d07297eb29fc683938c61d6bdd5717cafca86d51` |
| [NotoSansDevanagari-Medium.ttf](https://raw.githubusercontent.com/notofonts/notofonts.github.io/92d2ea744479d3379927f1fb5f8b0945dd0349b7/fonts/NotoSansDevanagari/unhinted/ttf/NotoSansDevanagari-Medium.ttf) | [NotoSansDevanagari-v2.007](https://github.com/notofonts/devanagari/releases/tag/NotoSansDevanagari-v2.007) | 2.007 | 184,468 | `bf141458ba69442b40126ec3ae083289dd3ca54bae43d5cbc6e27a59a8cfdc44` |
| [NotoSansThai-Medium.ttf](https://raw.githubusercontent.com/notofonts/notofonts.github.io/6da9d59fd18f429cb8dbfa87e87669204f77ddab/fonts/NotoSansThai/unhinted/ttf/NotoSansThai-Medium.ttf) | [NotoSansThai-v2.002](https://github.com/notofonts/thai/releases/tag/NotoSansThai-v2.002) | 2.002 | 20,868 | `043a0473caaca159557b0965709cbef586125167771e7714cc7163960175d2f9` |

## License and notice sources

All four fonts identify the SIL Open Font License 1.1 in their metadata. [OFL.txt](OFL.txt) combines the copyright notices from the four tag-pinned licenses and includes their shared license text:

- [Noto Sans upstream OFL.txt](https://raw.githubusercontent.com/notofonts/latin-greek-cyrillic/NotoSans-v2.015/OFL.txt)
- [Noto Sans Arabic upstream OFL.txt](https://raw.githubusercontent.com/notofonts/arabic/NotoSansArabic-v2.013/OFL.txt)
- [Noto Sans Devanagari upstream OFL.txt](https://raw.githubusercontent.com/notofonts/devanagari/NotoSansDevanagari-v2.007/OFL.txt)
- [Noto Sans Thai upstream OFL.txt](https://raw.githubusercontent.com/notofonts/thai/NotoSansThai-v2.002/OFL.txt)

## Verification

Compare the files in the packaged font directory with [SHA256SUMS.txt](SHA256SUMS.txt). A matching source checkout does not verify the copies shipped to users.
