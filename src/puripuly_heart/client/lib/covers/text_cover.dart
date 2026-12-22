import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../ui/kit.dart';

enum Writing {
  hints('vocabulary.terms', 'settings.section.custom_vocabulary'),
  prompt('prompt.text', 'settings.section.persona');

  const Writing(this.setting, this.title);

  final String setting;
  final String title;
}

List<String> hintTerms(String text) => {
  for (final term in text.split(RegExp(r'[,，、;\s]+')))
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
  late final Where _view;
  Object? _shown;
  String _sent = '';
  bool _touched = false;

  bool get _hints => widget.writing == Writing.hints;
  String get _setting => widget.writing.setting;

  String get _saved => _hints
      ? _app.core.settings.list(_setting).join(', ')
      : _app.core.settings.text(_setting);

  Object _value(String text) => _hints ? hintTerms(text).join('\n') : text;

  @override
  void initState() {
    super.initState();
    _view = _app.nav.view;
    _app.core.settings.addListener(_changed);
    _changed();
    if (!_hints) {
      _text.selection = const TextSelection.collapsed(offset: 0);
    }
    WidgetsBinding.instance.addPostFrameCallback((_) => _focus.requestFocus());
  }

  void _changed() {
    final saved = _saved;
    final value = _value(saved);
    if (value != _shown) {
      _shown = value;
      if (saved.trim() != _sent.trim() &&
          (!_touched || _text.text.isEmpty) &&
          value != _value(_text.text)) {
        _text.text = saved;
        _touched = false;
      }
    }
  }

  void _typed(String _) {
    _touched = true;
    _pause?.cancel();
    _pause = Timer(const Duration(milliseconds: 800), () {
      if (_hints || _text.text.trim().isNotEmpty) {
        _save(_text.text);
      }
    });
  }

  void _save(String text) {
    _pause?.cancel();
    _touched = false;
    if (_value(text) == _value(_saved)) {
      return;
    }
    if (!_hints) {
      _sent = text;
      unawaited(
        text.trim().isEmpty
            ? _restore()
            : _app.change({_setting: text}, gesture: _gesture, view: _view),
      );
      return;
    }
    var terms = hintTerms(text);
    final most = _app.core.rule(_setting)?.maxItems ?? terms.length;
    if (terms.length > most) {
      terms = terms.take(most).toList();
      _app.say('snackbar.custom_vocabulary_limit', values: {'max_terms': most});
    }
    _sent = terms.join(', ');
    unawaited(_app.change({_setting: terms}, gesture: _gesture, view: _view));
  }

  Future<void> _restore() => _app.recorded(
    () => _app.core.settings.apply({_setting: ''}),
    view: _view,
  );

  Future<void> _reset() async {
    if (_text.text.trim().isNotEmpty) {
      _save(_text.text);
    }
    _sent = '';
    await _restore();
    if (mounted) {
      _text.text = _saved;
      _touched = false;
    }
  }

  @override
  void dispose() {
    _pause?.cancel();
    final text = _text.text;
    if (_touched) {
      scheduleMicrotask(() => _save(text));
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
        SheetTop.words(text(widget.writing.title), right: _hints ? 160 : 400),
        if (!_hints)
          Positioned(
            right: 170,
            top: 38,
            width: 220,
            child: Align(
              alignment: Alignment.centerRight,
              child: FlatWord(text('settings.reset_prompt'), onTap: _reset),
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
