import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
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
  bool _wrong = false;

  @override
  void initState() {
    super.initState();
    _app.core.settings.addListener(_changed);
    for (final focus in _focus) {
      focus.addListener(_left);
    }
    _changed();
  }

  void _changed() {
    final saved = _app.core.settings.map(_field);
    for (final (index, port) in _ports.indexed) {
      if (!_focus[index].hasFocus) {
        _texts[index].text = '${saved[port] ?? ''}';
      }
    }
  }

  void _left() {
    if (!_focus.any((focus) => focus.hasFocus)) {
      _save();
    }
  }

  void _save() {
    final ports = [for (final text in _texts) int.tryParse(text.text) ?? 0];
    final wrong = ports.any((port) => port < 1 || port > 65535);
    if (mounted && wrong != _wrong) {
      setState(() => _wrong = wrong);
    }
    final saved = _app.core.settings.map(_field);
    if (wrong ||
        (ports[0] == saved[_ports[0]] && ports[1] == saved[_ports[1]])) {
      return;
    }
    unawaited(
      _app.change({
        _field: {...saved, _ports[0]: ports[0], _ports[1]: ports[1]},
      }),
    );
  }

  void _mode(String mode) {
    final saved = _app.core.settings.map(_field);
    setState(() => _wrong = false);
    _changed();
    unawaited(
      _app.change({
        _field: {...saved, 'mode': mode},
      }),
    );
  }

  @override
  void dispose() {
    if (_focus.any((focus) => focus.hasFocus)) {
      _save();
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
                                padding: const EdgeInsets.fromLTRB(6, 0, 0, 10),
                                child: FitText(
                                  text('settings.osc.$port'),
                                  size: 26,
                                  height: 1.3,
                                  color: tones.label,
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
                                      onSubmitted: (_) => _save(),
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
                      if (_wrong)
                        Padding(
                          padding: const EdgeInsets.only(top: 20, left: 6),
                          child: FitText(
                            text('settings.osc.invalid_port'),
                            size: 26,
                            color: tones.primary,
                          ),
                        ),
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
