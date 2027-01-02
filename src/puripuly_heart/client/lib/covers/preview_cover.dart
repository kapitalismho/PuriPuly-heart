import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../app/preview.dart';
import '../ui/fit_text.dart';
import '../ui/kit.dart';
import '../ui/tokens.dart';
import 'consent_cover.dart';
import 'keys_cover.dart';
import 'letter_cover.dart';
import 'link_cover.dart';
import 'qwen_cover.dart';
import 'sign_in_cover.dart';

typedef _Group = (String, List<(String, VoidCallback)>);

final class PreviewCover extends CoverPage {
  @override
  String get name => 'preview';

  @override
  bool get once => true;

  @override
  Widget build(BuildContext context) {
    final preview = context.app.preview!;
    void page(CoverPage page) => preview.open(page);
    final columns = <List<_Group>>[
      [
        (
          'Intro',
          [
            ('New user', () => preview.intro(Intro.newcomer)),
            ('Existing user', () => preview.intro(Intro.returning)),
            ('Voice Control', () => preview.showVoice(VoicePreview.replay)),
            ('Photo translation', preview.showPhotoGuide),
          ],
        ),
        (
          'Notices',
          [
            ('Listening consent', () => page(ConsentCover(() {}))),
            ('Direct Link', () => page(LinkNotice(() {}))),
            ('Voice Control', () => preview.showVoice(VoicePreview.notice)),
            ('Founder letter', () => page(LetterCover())),
          ],
        ),
      ],
      [
        (
          'Sign-in and keys',
          [
            ('Discord', () => page(SignInCover(Provider.discord))),
            ('QQ', () => page(SignInCover(Provider.qq))),
            ('ChatGPT', () => page(SignInCover(Provider.chatgpt))),
            ('Key', () => page(KeyCover('deepgram_api_key'))),
            (
              'Key, warning',
              () => page(
                KeyCover('deepgram_api_key', warn: true, useLocal: () {}),
              ),
            ),
            ('Qwen key', () => page(QwenCover())),
            (
              'Qwen key, warning',
              () => page(QwenCover(warn: true, useLocal: () {})),
            ),
          ],
        ),
      ],
      [
        (
          'Screens (NEXT steps through)',
          [
            ('Dashboard', preview.dashboard),
            ('Direct Link', preview.link),
            ('Captions failed', preview.captions),
          ],
        ),
        (
          'Bar at the bottom',
          [
            ('Update', preview.update),
            ('GitHub star', preview.star),
            ('Error', preview.error),
          ],
        ),
      ],
    ];
    return Stack(
      fit: StackFit.expand,
      children: [
        SheetTop.words('Debug preview', right: 340),
        SheetBody(
          child: Row(
            crossAxisAlignment: CrossAxisAlignment.start,
            spacing: 24,
            children: [
              for (final groups in columns)
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      for (final (title, items) in groups) ...[
                        Padding(
                          padding: const EdgeInsets.only(bottom: 10),
                          child: FitText(
                            title,
                            size: 22,
                            color: Tones.of(context).label,
                          ),
                        ),
                        for (final (label, onTap) in items)
                          Padding(
                            padding: const EdgeInsets.only(bottom: 16),
                            child: KeyCap(
                              label,
                              size: KeySize.sub,
                              height: 52,
                              onTap: onTap,
                            ),
                          ),
                        const SizedBox(height: 14),
                      ],
                    ],
                  ),
                ),
            ],
          ),
        ),
      ],
    );
  }
}
