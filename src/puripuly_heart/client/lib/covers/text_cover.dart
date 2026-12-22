import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../core/protocol.dart';
import '../ui/kit.dart';

enum Writing {
  hints('vocabulary.terms', 'settings.section.custom_vocabulary'),
  prompt('prompt.text', 'settings.section.persona');

  const Writing(this.setting, this.title);

  final String setting;
  final String title;
}

List<String> hintTerms(String text) => {
  for (final term in text.split(RegExp(r'[,，、;\n]')))
    if (term.trim().isNotEmpty) term.trim(),
}.toList();

final class TextCover extends CoverPage {
  TextCover(this.writing);

  final Writing writing;

  @override
  String get name => 'text:${writing.name}';

  @override
  Widget build(BuildContext context) => _TextSheet(writing: writing);
}

class _TextSheet extends StatefulWidget {
  const _TextSheet({required this.writing});

  final Writing writing;

  @override
  State<_TextSheet> createState() => _TextSheetState();
}

class _TextSheetState extends State<_TextSheet> {
  final _text = TextEditingController();
  final _focus = FocusNode();
  late final AppModel _app = context.app;
  final _gesture = Object();
  Timer? _pause;
  Object? _shown;

  bool get _hints => widget.writing == Writing.hints;
  String get _setting => widget.writing.setting;

  String get _saved => _hints
      ? _app.core.settings.list(_setting).join(', ')
      : _app.core.settings.text(_setting);

  Object _value(String text) => _hints ? hintTerms(text).join('\n') : text;

  @override
  void initState() {
    super.initState();
    _app.core.settings.addListener(_changed);
    _changed();
    WidgetsBinding.instance.addPostFrameCallback((_) => _focus.requestFocus());
  }

  void _changed() {
    final saved = _saved;
    final value = _value(saved);
    if (value != _shown) {
      _shown = value;
      if (value != _value(_text.text)) {
        _text.text = saved;
      }
    }
  }

  void _typed(String _) {
    _pause?.cancel();
    _pause = Timer(const Duration(milliseconds: 800), _save);
  }

  void _save() {
    _pause?.cancel();
    _pause = null;
    final value = _value(_text.text);
    if (value == _value(_saved)) {
      return;
    }
    if (!_hints) {
      _shown = value;
      unawaited(_app.change({_setting: _text.text}, gesture: _gesture));
      return;
    }
    var terms = hintTerms(_text.text);
    final most = _app.core.rule(_setting)?.maxItems ?? terms.length;
    if (terms.length > most) {
      terms = terms.take(most).toList();
      _app.say('snackbar.custom_vocabulary_limit', values: {'max_terms': most});
    }
    _shown = terms.join('\n');
    unawaited(_app.change({_setting: terms}, gesture: _gesture));
  }

  @override
  void dispose() {
    if (_pause != null) {
      _save();
    }
    _app.core.settings.removeListener(_changed);
    _text.dispose();
    _focus.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final text = _app.text;
    return Stack(
      fit: StackFit.expand,
      children: [
        SheetTop.words(
          text(widget.writing.title),
          right: _hints ? 160 : 400,
        ),
        if (!_hints)
          Positioned(
            right: 170,
            top: 38,
            width: 220,
            child: Align(
              alignment: Alignment.centerRight,
              child: FlatWord(
                text('settings.reset_prompt'),
                onTap: () {
                  _pause?.cancel();
                  _pause = null;
                  unawaited(
                    _app.recorded(
                      () => _app.core.run(const PromptResetCommand()),
                    ),
                  );
                },
              ),
            ),
          ),
        SheetBody(
          child: Well(
            padding: const EdgeInsets.fromLTRB(26, 26, 20, 20),
            child: Entry(
              controller: _text,
              focusNode: _focus,
              size: 28,
              lineHeight: 1.5,
              expands: true,
              onChanged: _typed,
            ),
          ),
        ),
      ],
    );
  }
}
