import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/gestures.dart';
import 'package:flutter/widgets.dart';

import '../app/choosing.dart';
import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../core/language_order.dart';
import '../core/protocol.dart';
import '../core/search.dart';
import '../screens/deck.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/glide.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'search_field.dart';

const _common = [
  'ja',
  'ko',
  'en',
  'zh-CN',
  'zh-TW',
  'th',
  'es',
  'fr',
  'de',
  'ru',
  'pt',
  'id',
];

final class LanguageCover extends CoverPage {
  LanguageCover(this.field, {this.slot});

  final String field;
  final int? slot;

  @override
  String get name => 'language:$field:${slot ?? ''}';

  @override
  Widget build(BuildContext context) =>
      _LanguageSheet(page: this, choosing: context.app.choosing(slot));
}

class _LanguageSheet extends StatefulWidget {
  const _LanguageSheet({required this.page, required this.choosing});

  final LanguageCover page;
  final Choosing choosing;

  @override
  State<_LanguageSheet> createState() => _LanguageSheetState();
}

const _columns = 3;
const _rows = 3;
const _gap = 34.0;
const _margin = 12.0;

GridView languageGrid({
  required LeafController controller,
  required double height,
  required int count,
  required IndexedWidgetBuilder itemBuilder,
}) {
  final lines = math.max(1, (count / _columns).ceil());
  final leaves = (lines / _rows).ceil();
  final pitch = controller.step / _rows;
  return GridView.builder(
    key: ObjectKey(controller),
    controller: controller,
    physics: const NeverScrollableScrollPhysics(),
    clipBehavior: Clip.none,
    padding: EdgeInsets.fromLTRB(
      _margin,
      _margin,
      _margin,
      math.max(
        0,
        height - _margin + _gap + ((leaves - 1) * _rows - lines) * pitch,
      ),
    ),
    gridDelegate: SliverGridDelegateWithFixedCrossAxisCount(
      crossAxisCount: _columns,
      mainAxisExtent: pitch - _gap,
      mainAxisSpacing: _gap,
      crossAxisSpacing: 20,
    ),
    itemCount: count,
    itemBuilder: itemBuilder,
  );
}

class _LanguageSheetState extends State<_LanguageSheet> {
  static const _hints = 'peer_expected_languages';
  static const _leaf = 684.0;

  late final Set<String> _used;
  late final List<String> _all = [if (_second) '', ..._arrange()];
  late List<String> _entries = _all;
  late final double _head = _source ? 200 : 74;
  late final double _pitch = (_leaf - _head) / _rows;
  late LeafController _leaves;
  late final OpenCover _cover = CoverScope.of(context);
  final _search = TextEditingController();

  String get _field => widget.page.field;
  bool get _source => _field == 'languages.peer_source';
  bool get _second => _field.contains('secondary');
  bool get _auto => _source && widget.choosing[_field] == 'auto';
  bool get _live => widget.page.slot == null;
  bool get _hinting =>
      _auto && _live && (widget.choosing.rule(_hints)?.applies ?? false);

  @override
  void initState() {
    super.initState();
    final chosen = widget.choosing[_field] as String? ?? '';
    final hints = _hinting
        ? context.app.core.settings.list(_hints)
        : const <String>[];
    final start = _all.indexWhere(
      (code) => hints.isEmpty ? code == chosen : hints.contains(code),
    );
    _leaves = LeafController(
      step: _pitch * _rows,
      leaf: math.max(0, start) ~/ (_columns * _rows),
    );
    _cover.onTurn = _leaves.turn;
  }

  @override
  void dispose() {
    _search.dispose();
    _cover.onTurn = null;
    _leaves.dispose();
    super.dispose();
  }

  void _searchChanged() {
    final previous = _leaves;
    setState(() {
      _entries = languagesMatching(context.app.text, _all, _search.text);
      _leaves = LeafController(step: previous.step);
    });
    _cover.onTurn = _leaves.turn;
    WidgetsBinding.instance.addPostFrameCallback((_) => previous.dispose());
  }

  void _flick(DragEndDetails details) {
    final speed = details.primaryVelocity ?? 0;
    if (speed != 0) {
      _leaves.turn(speed < 0 ? 1 : -1);
    }
  }

  List<String> _arrange() {
    final app = context.app;
    final choices = widget.choosing.rule(_field)?.options ?? const <Option>[];
    final all = [
      for (final option in choices)
        if (option.value case final String code
            when code.isNotEmpty && code != 'auto')
          code,
    ];
    _used = {
      app.text.locale,
      for (final slot in app.core.presets.value?.slots ?? const <PresetSlot>[])
        for (final MapEntry(:key, :value)
            in slot.values?.entries ?? const <MapEntry<String, String>>[])
          if (key.startsWith('languages.') &&
              value.isNotEmpty &&
              value != 'auto')
            value,
      for (final fields in languageFields)
        for (final field in fields)
          if (app.core.settings[field] case final String code
              when code.isNotEmpty && code != 'auto')
            code,
      ...?app.core.choices.value?.recentLanguages,
    };
    final rest = inReadingOrder(app.text, all);
    return {
      for (final code in [..._used, ..._common, ...rest])
        if (all.contains(code)) code,
    }.toList();
  }

  Future<void> _pick(String code) async {
    final app = context.app;
    if (_hinting) {
      final hints = [...app.core.settings.list(_hints)];
      hints.contains(code) ? hints.remove(code) : hints.add(code);
      await widget.choosing.write({_hints: hints});
      return;
    }
    unawaited(widget.choosing.write({_field: code}));
    await Future<void>.delayed(const Duration(milliseconds: 190));
    app.nav.close(page: widget.page);
  }

  void _toggleAuto() {
    final app = context.app;
    final hints = _live ? app.core.settings.list(_hints) : const <String>[];
    final target = widget.choosing['languages.target'] as String? ?? 'en';
    unawaited(
      widget.choosing.write({
        _field: _auto ? hints.firstOrNull ?? target : 'auto',
      }),
    );
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: widget.choosing,
    builder: (context, _) => _build(context),
  );

  Widget _build(BuildContext context) {
    final app = context.app;
    final text = app.text;
    final tones = Tones.of(context);
    final choosing = widget.choosing;
    final pairs = Pairs.of((key) => choosing[key]);
    final cell = languageFields.indexWhere((fields) => fields.contains(_field));
    final index = languageFields[cell].indexOf(_field);
    final row = cell ~/ 2;
    final rule = choosing.rule(_field);
    final options = {
      for (final option in rule?.options ?? const <Option>[])
        option.value: option,
    };
    final chosen = choosing[_field] as String? ?? '';
    final hints = _hinting ? app.core.settings.list(_hints) : const <String>[];
    final auto = options['auto'];

    List<Widget> side(int at) {
      final words = pairs.cells[at];
      return [
        for (final (word, code) in words.indexed) ...[
          if (word > 0) const SizedBox(width: 12),
          if (at == cell && word == index)
            Mark(
              child: FitText(languageName(text, code), size: 44, height: 1.15),
            )
          else
            FitText(languageName(text, code), size: 44, height: 1.15),
        ],
        if (at == cell && index >= words.length) ...[
          const SizedBox(width: 24),
          const Mark(child: FitText('+', size: 44, height: 1.15)),
        ],
      ];
    }

    return Stack(
      fit: StackFit.expand,
      children: [
        SheetTop(
          child: FittedBox(
            fit: BoxFit.scaleDown,
            alignment: Alignment.centerLeft,
            child: Row(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.baseline,
              textBaseline: TextBaseline.alphabetic,
              children: [
                Transform.translate(
                  offset: const Offset(0, 5),
                  child: Glyph(
                    row == 0 ? Icons$.mic : Icons$.headset,
                    size: 40,
                    color: tones.label,
                  ),
                ),
                const SizedBox(width: 18),
                ...side(row * 2),
                const Padding(
                  padding: EdgeInsets.symmetric(horizontal: 12),
                  child: FitText('→', size: 44, height: 1.15),
                ),
                ...side(row * 2 + 1),
              ],
            ),
          ),
        ),
        SheetBody(
          bottom: 0,
          child: Stack(
            clipBehavior: Clip.none,
            children: [
              if (_source)
                Positioned(
                  left: 0,
                  right: 0,
                  top: 0,
                  child: _AutoKey(
                    on: _auto,
                    enabled: auto?.selectable ?? false,
                    note: _hinting
                        ? text('settings.peer_auto_languages.title')
                        : '',
                    onTap: auto?.selectable ?? false
                        ? _toggleAuto
                        : () => auto?.reason == null
                              ? null
                              : app.tell(auto!.reason!),
                  ),
                ),
              Positioned(
                left: 0,
                right: 0,
                top: _source ? 126 : 0,
                child: SearchField(
                  controller: _search,
                  hint: text('dashboard.language.search_placeholder'),
                  onChanged: _searchChanged,
                ),
              ),
              Positioned.fill(
                left: -_margin,
                right: -_margin,
                top: _head - _margin,
                child: ClipRect(
                  child: GestureDetector(
                    supportedDevices: const {
                      PointerDeviceKind.touch,
                      PointerDeviceKind.stylus,
                      PointerDeviceKind.invertedStylus,
                    },
                    onVerticalDragEnd: _flick,
                    child: ValueListenableBuilder(
                      valueListenable: _cover.pull,
                      builder: (context, pull, child) => Transform.translate(
                        offset: Offset(0, pull),
                        child: child,
                      ),
                      child: ScrollConfiguration(
                        behavior: const PlainScroll(),
                        child: LayoutBuilder(
                          builder: (context, box) => languageGrid(
                            controller: _leaves,
                            height: box.maxHeight,
                            count: _entries.length,
                            itemBuilder: (context, at) {
                              final code = _entries[at];
                              final option = options[code];
                              final on = _hinting
                                  ? hints.contains(code)
                                  : !_auto && code == chosen;
                              final open = option?.selectable ?? true;
                              return KeyCap(
                                code.isEmpty
                                    ? text(
                                        'dashboard.language.secondary_target.none',
                                      )
                                    : text.language(code),
                                depth: 16,
                                height: _pitch - _gap,
                                textSize: 48,
                                lines: 1,
                                strong: true,
                                on: on,
                                tone: _used.contains(code)
                                    ? KeyTone.tonal
                                    : KeyTone.normal,
                                enabled: open,
                                onBlocked: () => option?.reason == null
                                    ? null
                                    : app.tell(option!.reason!),
                                onTap: () => _pick(code),
                              );
                            },
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class _AutoKey extends StatelessWidget {
  const _AutoKey({
    required this.on,
    required this.enabled,
    required this.note,
    required this.onTap,
  });

  final bool on;
  final bool enabled;
  final String note;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final key = Slab(
      kind: keyKind(context, depth: 14, tone: KeyTone.tonal),
      height: 108,
      on: on,
      onTap: onTap,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 20),
        child: Row(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            FitText(
              context.app.text('dashboard.peer_source.automatic'),
              size: 40,
            ),
            if (on && note.isNotEmpty) ...[
              const SizedBox(width: 26),
              Flexible(child: FitText(note, size: 28, opacity: .85)),
            ],
          ],
        ),
      ),
    );
    return Enter(
      kind: EnterKind.key,
      child: enabled ? key : Opacity(opacity: .45, child: key),
    );
  }
}
