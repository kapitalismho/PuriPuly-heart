import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/kit.dart';
import '../ui/tokens.dart';

const defaultChatboxFormat =
    r'{previous_original:10} ({previous_translation})\n\n{original}\n{translation}';
const sourceChatboxFormat = '{original} ({translation})';
const _mostCharacters = 120;

final _previous = RegExp(r'\{previous_(?:original|translation)(?::\d+)?\}');
final _placeholder = RegExp(
  r'\{(original|translation)\}|\{previous_(original|translation)(?::\d+)?\}',
);

List<String> _lines(String format) =>
    format.replaceAll(r'\n', '\n').split('\n');

bool validChatboxFormat(String format) =>
    format.runes.length <= _mostCharacters &&
    _lines(format).any(
      (line) => line.contains('{translation}') && !_previous.hasMatch(line),
    );

String formatChatbox(
  String format, {
  required String original,
  required String translation,
  required String previousOriginal,
  required String previousTranslation,
}) {
  final lines = _lines(format)
      .map(
        (line) => line.replaceAllMapped(
          _placeholder,
          (match) => switch ((match[1], match[2])) {
            ('original', _) => original,
            ('translation', _) => translation,
            (_, 'original') => previousOriginal,
            _ => previousTranslation,
          },
        ),
      )
      .toList();
  while (lines.isNotEmpty && lines.first.trim().isEmpty) {
    lines.removeAt(0);
  }
  while (lines.isNotEmpty && lines.last.trim().isEmpty) {
    lines.removeLast();
  }
  return lines.join('\n');
}

String chatboxSample(AppModel app, String source, String format) {
  final text = app.text;
  String sample(String name) => text('settings.chatbox_source.sample_$name');
  return switch (source) {
    'off' => sample('translation'),
    _ => formatChatbox(
      source == 'on' ? sourceChatboxFormat : format,
      original: sample('original'),
      translation: sample('translation'),
      previousOriginal: sample('previous_original'),
      previousTranslation: sample('previous_translation'),
    ),
  };
}

class Bubble extends StatelessWidget {
  const Bubble({
    super.key,
    required this.child,
    this.radius = 28,
    this.padding = const EdgeInsets.symmetric(horizontal: 26, vertical: 24),
    this.color,
  });

  final Widget child;
  final double radius;
  final EdgeInsets padding;
  final Color? color;

  @override
  Widget build(BuildContext context) => CustomPaint(
    painter: _BubblePainter(color ?? Tones.of(context).skin, radius),
    child: Padding(padding: padding, child: child),
  );
}

class _BubblePainter extends CustomPainter {
  const _BubblePainter(this.color, this.radius);

  final Color color;
  final double radius;

  @override
  void paint(Canvas canvas, Size size) {
    final middle = size.width / 2;
    canvas.drawPath(
      Path()
        ..addRRect(
          RRect.fromRectAndRadius(Offset.zero & size, Radius.circular(radius)),
        )
        ..addPolygon([
          Offset(middle - 22, size.height - 10),
          Offset(middle + 22, size.height - 10),
          Offset(middle, size.height + 20),
        ], true),
      Paint()..color = color,
    );
  }

  @override
  bool shouldRepaint(_BubblePainter old) =>
      old.color != color || old.radius != radius;
}

final class ChatboxCover extends CoverPage {
  @override
  String get name => 'chatbox';

  @override
  Widget build(BuildContext context) => const _ChatboxSheet();
}

class _ChatboxSheet extends StatefulWidget {
  const _ChatboxSheet();

  @override
  State<_ChatboxSheet> createState() => _ChatboxSheetState();
}

class _ChatboxSheetState extends State<_ChatboxSheet> {
  static const _source = 'chatbox.source';
  static const _custom = 'chatbox.custom_format';

  final _text = TextEditingController();
  late final AppModel _app = context.app;
  late final Where _view;
  String _shown = '';
  String _usable = '';

  String get _draft =>
      _text.text.replaceAll('\r\n', '\n').replaceAll('\n', r'\n');

  String get _saved => _app.core.settings.text(_custom);

  @override
  void initState() {
    super.initState();
    _view = _app.nav.view;
    _app.core.settings.addListener(_changed);
    _text.addListener(_typed);
    _changed();
  }

  void _typed() {
    final draft = _draft;
    if (validChatboxFormat(draft)) {
      _usable = draft;
    }
  }

  void _changed() {
    final saved = _saved;
    if (saved != _shown) {
      if (_draft == _shown) {
        _write(saved);
      }
      _shown = saved;
    }
  }

  void _write(String format) => _text.text = format.replaceAll(r'\n', '\n');

  void _save() {
    final draft = _draft;
    if (draft != _saved && validChatboxFormat(draft)) {
      unawaited(_app.change({_custom: draft}, view: _view));
    }
  }

  void _reset() {
    _write(defaultChatboxFormat);
    _save();
  }

  void _choose(String mode) => unawaited(
    _app.change({
      _source: mode,
      if (_draft == _usable && _usable != _saved) _custom: _usable,
    }, view: _view),
  );

  @override
  void dispose() {
    final usable = _usable;
    if (_draft != _shown && usable != _shown) {
      scheduleMicrotask(
        () => unawaited(_app.change({_custom: usable}, view: _view)),
      );
    }
    _app.core.settings.removeListener(_changed);
    _text.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: Listenable.merge([_app.live, _text]),
    builder: (context, _) => _build(context),
  );

  Widget _build(BuildContext context) {
    final text = _app.text;
    final tones = Tones.of(context);
    final source = _app.core.settings.text(_source);
    final custom = source == 'custom';
    final draft = _draft;
    final valid = validChatboxFormat(draft);
    final sample = chatboxSample(_app, source, _usable);
    return Stack(
      fit: StackFit.expand,
      children: [
        SheetTop.words(text('settings.chatbox_include_source')),
        SheetBody(
          child: Row(
            children: [
              Expanded(
                child: Column(
                  children: [
                    Expanded(
                      child: Center(
                        child: ConstrainedBox(
                          constraints: BoxConstraints(
                            maxWidth: 480,
                            maxHeight: custom ? 320 : 440,
                          ),
                          child: Bubble(
                            radius: 44,
                            padding: const EdgeInsets.symmetric(
                              horizontal: 48,
                              vertical: 40,
                            ),
                            child: InkFade(
                              color: tones.on,
                              child: FitText(
                                sample,
                                size: 50,
                                lines: null,
                                height: 1.35,
                                align: TextAlign.center,
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                    if (custom)
                      Enter(
                        kind: EnterKind.item,
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.stretch,
                          children: [
                            Row(
                              children: [
                                Expanded(
                                  child: FitText(
                                    valid
                                        ? ''
                                        : text(
                                            draft.runes.length > _mostCharacters
                                                ? 'settings.chatbox_source.format_too_long'
                                                : 'settings.chatbox_source.format_invalid',
                                          ),
                                    size: 22,
                                    color: tones.primary,
                                  ),
                                ),
                                const SizedBox(width: 20),
                                FlatWord(
                                  text('settings.chatbox_source.reset'),
                                  size: 24,
                                  onTap: _reset,
                                ),
                              ],
                            ),
                            const SizedBox(height: 14),
                            Focus(
                              onFocusChange: (focused) =>
                                  focused ? null : _save(),
                              child: Well(
                                height: 204,
                                padding: const EdgeInsets.fromLTRB(
                                  26,
                                  18,
                                  20,
                                  10,
                                ),
                                child: Entry(
                                  controller: _text,
                                  size: 24,
                                  lineHeight: 1.35,
                                  expands: true,
                                ),
                              ),
                            ),
                          ],
                        ),
                      ),
                  ],
                ),
              ),
              const SizedBox(width: 48),
              SizedBox(
                width: 356,
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    for (final (index, mode) in const [
                      'off',
                      'on',
                      'custom',
                    ].indexed) ...[
                      if (index > 0) const SizedBox(height: 26),
                      KeyCap(
                        text('settings.chatbox_source.$mode'),
                        size: KeySize.value,
                        on: mode == source,
                        onTap: () => _choose(mode),
                      ),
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
