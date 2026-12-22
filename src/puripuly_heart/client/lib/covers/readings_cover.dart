import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../core/protocol.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/fonts.dart';
import '../ui/kit.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'models_cover.dart';

const readingFields = [
  ('readings.japanese_furigana', '今日', 'きょう'),
  ('readings.korean_romanization', '오늘', 'oneul'),
  ('readings.mandarin_pinyin', '今天', 'jīntiān'),
];

final class ReadingsCover extends CoverPage {
  @override
  String get name => 'readings';

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    unawaited(loadCaptionFonts());
    return ListenableBuilder(
      listenable: Listenable.merge([app.live, app.core.models]),
      builder: (context, _) {
        final text = app.text;
        return Stack(
          fit: StackFit.expand,
          children: [
            SheetTop.words(text('settings.readings')),
            SheetBody(
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  for (final (index, (field, word, reading))
                      in readingFields.indexed) ...[
                    if (index > 0) const SizedBox(width: 16),
                    Expanded(
                      child: Enter(
                        kind: EnterKind.key,
                        child: _ReadingKey(
                          word: word,
                          reading: reading,
                          name: text('settings.$field'),
                          note: _files(app, field),
                          on: app.core.settings.flag(field),
                          onTap: () => app.change({
                            field: !app.core.settings.flag(field),
                          }),
                        ),
                      ),
                    ),
                  ],
                ],
              ),
            ),
          ],
        );
      },
    );
  }

  static String _files(AppModel app, String field) {
    final needs = app.core.rule(field)?.needs;
    if (needs?.kind != NeedKind.model) {
      return '';
    }
    final model = app.core.model(needs!.id);
    return switch (model) {
      null || ModelEntry(status: 'installed') => '',
      ModelEntry(:final progressPercent?) => '$progressPercent%',
      _ => fileSize(model.sizeBytes),
    };
  }
}

class _ReadingKey extends StatelessWidget {
  const _ReadingKey({
    required this.word,
    required this.reading,
    required this.name,
    required this.note,
    required this.on,
    required this.onTap,
  });

  final String word;
  final String reading;
  final String name;
  final String note;
  final bool on;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => Slab(
    kind: keyKind(context, depth: 16, strong: true),
    height: 640,
    on: on,
    onTap: onTap,
    label: name,
    child: Padding(
      padding: const EdgeInsets.symmetric(horizontal: 24),
      child: Column(
        children: [
          SizedBox(
            height: 460,
            child: Center(
              child: Builder(
                builder: (context) {
                  final ink = Ink.of(context);
                  return Column(
                    mainAxisSize: MainAxisSize.min,
                    children: [
                      Text(
                        reading,
                        style: captionTextStyle(
                          40,
                          height: 1.25,
                        ).copyWith(color: ink),
                      ),
                      Text(
                        word,
                        style: captionTextStyle(
                          96,
                          height: 1.1,
                        ).copyWith(color: ink),
                      ),
                    ],
                  );
                },
              ),
            ),
          ),
          SizedBox(
            height: 84,
            child: Center(
              child: FitText(
                name,
                size: 34,
                lines: 2,
                height: 1.12,
                align: TextAlign.center,
              ),
            ),
          ),
          if (note.isNotEmpty)
            FitText(
              note,
              size: 26,
              color: on ? null : Tones.of(context).label,
            ),
        ],
      ),
    ),
  );
}
