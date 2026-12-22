import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../app/toasts.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/kit.dart';
import '../ui/tokens.dart';

final class OscCover extends CoverPage {
  @override
  String get name => 'osc';

  @override
  Widget build(BuildContext context) => const _OscSheet();
}

class _OscSheet extends StatefulWidget {
  const _OscSheet();

  @override
  State<_OscSheet> createState() => _OscSheetState();
}

class _OscSheetState extends State<_OscSheet> {
  static const _field = 'osc.connection';
  static const _ports = ['send_port', 'receive_port'];

  final _texts = [TextEditingController(), TextEditingController()];
  final _focus = [FocusNode(), FocusNode()];
  late final AppModel _app = context.app;
  late final Where _view;
  final _shown = ['', ''];
  final _wrong = [false, false];

  @override
  void initState() {
    super.initState();
    _view = _app.nav.view;
    _app.core.settings.addListener(_changed);
    for (final (index, focus) in _focus.indexed) {
      focus.addListener(() => focus.hasFocus ? null : _save(index));
    }
    _changed();
  }

  void _changed() {
    final saved = _app.core.settings.map(_field);
    for (final (index, port) in _ports.indexed) {
      final value = '${saved[port] ?? ''}';
      if (value != _shown[index]) {
        if (_texts[index].text == _shown[index]) {
          _texts[index].text = value;
          _wrong[index] = false;
        }
        _shown[index] = value;
      }
    }
  }

  int? _port(int index) => switch (int.tryParse(_texts[index].text)) {
    final port? when port >= 1 && port <= 65535 => port,
    _ => null,
  };

  void _write(Map<String, Object?> changes) {
    final saved = _app.core.settings.map(_field);
    if (changes.entries.any((entry) => saved[entry.key] != entry.value)) {
      unawaited(
        _app.change({
          _field: {...saved, ...changes},
        }, view: _view),
      );
    }
  }

  void _save(int index) {
    final port = _port(index);
    setState(() => _wrong[index] = port == null);
    if (port != null) {
      _write({_ports[index]: port});
    }
  }

  void _mode(String mode) {
    final manual = _app.core.settings.map(_field)['mode'] == 'manual';
    final ports = [_port(0), _port(1)];
    if (manual && ports.contains(null)) {
      setState(() {
        for (final (index, port) in ports.indexed) {
          _wrong[index] = port == null;
        }
      });
      return;
    }
    _write({
      if (manual)
        for (final (index, port) in ports.indexed) _ports[index]: port,
      'mode': mode,
    });
  }

  @override
  void dispose() {
    final ports = {
      for (final (index, port) in _ports.indexed)
        if (_texts[index].text != _shown[index]) port: _port(index),
    };
    if (ports.isNotEmpty) {
      scheduleMicrotask(() {
        if (ports.containsValue(null)) {
          _app.say('settings.osc.invalid_port', tone: ToastTone.warn);
        }
        _write({
          for (final MapEntry(:key, :value) in ports.entries) key: ?value,
        });
      });
    }
    _app.core.settings.removeListener(_changed);
    for (final text in _texts) {
      text.dispose();
    }
    for (final focus in _focus) {
      focus.dispose();
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: Listenable.merge([_app.live, _app.core.osc]),
    builder: (context, _) => _build(context),
  );

  Widget _build(BuildContext context) {
    final text = _app.text;
    final tones = Tones.of(context);
    final saved = _app.core.settings.map(_field);
    final mode = saved['mode'] as String? ?? 'automatic';
    final osc = _app.core.osc.value;
    final used = [osc?.sendPort, osc?.receivePort];
    return Stack(
      fit: StackFit.expand,
      children: [
        SheetTop.words(text('settings.osc.connection.title')),
        SheetBody(
          child: Row(
            children: [
              Expanded(
                child: AnimatedOpacity(
                  duration: Time.hover,
                  opacity: mode == 'off' ? .35 : 1,
                  child: Column(
                    mainAxisAlignment: MainAxisAlignment.center,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      for (final (index, port) in _ports.indexed) ...[
                        if (index > 0) const SizedBox(height: 36),
                        Enter(
                          kind: EnterKind.item,
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.stretch,
                            children: [
                              Padding(
                                padding: const EdgeInsets.fromLTRB(6, 0, 6, 10),
                                child: Row(
                                  children: [
                                    FitText(
                                      text('settings.osc.$port'),
                                      size: 26,
                                      color: tones.label,
                                    ),
                                    if (mode == 'manual' && _wrong[index]) ...[
                                      const SizedBox(width: 24),
                                      Expanded(
                                        child: FitText(
                                          text('settings.osc.invalid_port'),
                                          size: 22,
                                          align: TextAlign.end,
                                          color: tones.primary,
                                        ),
                                      ),
                                    ],
                                  ],
                                ),
                              ),
                              if (mode == 'manual')
                                Well(
                                  height: 170,
                                  child: Align(
                                    alignment: Alignment.centerLeft,
                                    child: Entry(
                                      controller: _texts[index],
                                      focusNode: _focus[index],
                                      size: 120,
                                      lineHeight: 1,
                                      maxLength: 5,
                                      formatters: [
                                        FilteringTextInputFormatter.digitsOnly,
                                      ],
                                      onSubmitted: (_) => _save(index),
                                    ),
                                  ),
                                )
                              else
                                SizedBox(
                                  height: 170,
                                  child: Padding(
                                    padding: const EdgeInsets.only(left: 6),
                                    child: Align(
                                      alignment: Alignment.centerLeft,
                                      child: FitText(
                                        '${used[index] ?? saved[port] ?? ''}',
                                        size: 120,
                                        height: 1,
                                      ),
                                    ),
                                  ),
                                ),
                            ],
                          ),
                        ),
                      ],
                    ],
                  ),
                ),
              ),
              const SizedBox(width: 48),
              SizedBox(
                width: 356,
                child: Column(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    for (final (index, option) in const [
                      'automatic',
                      'manual',
                      'off',
                    ].indexed) ...[
                      if (index > 0) const SizedBox(height: 26),
                      KeyCap(
                        text('settings.osc.mode.$option'),
                        size: KeySize.value,
                        on: option == mode,
                        onTap: () => _mode(option),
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
