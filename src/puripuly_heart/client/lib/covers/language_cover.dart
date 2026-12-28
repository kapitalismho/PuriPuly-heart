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
import '../core/tinyasr.dart';
import '../screens/deck.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/glide.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'models_cover.dart';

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

class _LanguageSheetState extends State<_LanguageSheet> {
  static const _hints = 'peer_expected_languages';
  static const _columns = 3;
  static const _rows = 3;
  static const _gap = 34.0;
  static const _margin = 12.0;
  static const _leaf = 684.0;

  late final Set<String> _used;
  late final List<String> _allEntries = [if (_second) '', ..._arrange()];
  late LeafController _leaves;
  late final OpenCover _cover = CoverScope.of(context);
  final _search = TextEditingController();
  String? _pendingDownloadCode;

  String get _field => widget.page.field;
  bool get _source => _field == 'languages.peer_source';
  bool get _second => _field.contains('secondary');
  bool get _auto => _source && widget.choosing[_field] == 'auto';
  bool get _live => widget.page.slot == null;
  bool get _hinting =>
      _auto && _live && (widget.choosing.rule(_hints)?.applies ?? false);

  bool get _isTinyAsrSource {
    if (_field == 'languages.peer_source') {
      return widget.choosing['recognition.peer'] == 'local_tinyasr';
    }
    if (_field == 'languages.source' || _field == 'languages.secondary_source') {
      return widget.choosing['recognition.self'] == 'local_tinyasr';
    }
    return false;
  }

  double _headHeight(bool showDownloadBanner) {
    var height = 0.0;
    if (_source) {
      height += _isTinyAsrSource ? 126 : 144;
    }
    if (_isTinyAsrSource) {
      height += 74;
      if (showDownloadBanner) {
        height += 76;
      }
    }
    return height;
  }

  @override
  void initState() {
    super.initState();
    final chosen = widget.choosing[_field] as String? ?? '';
    final hints = _hinting
        ? context.app.core.settings.list(_hints)
        : const <String>[];
    final start = _allEntries.indexWhere(
      (code) => hints.isEmpty ? code == chosen : hints.contains(code),
    );
    final baseHead = _headHeight(false);
    final pitch = (_leaf - baseHead) / _rows;
    _leaves = LeafController(
      step: pitch * _rows,
      leaf: math.max(0, start) ~/ (_columns * _rows),
    );
    _cover.onTurn = _leaves.turn;
    if (_isTinyAsrSource) {
      unawaited(context.app.core.run(const ModelsRefreshCommand()));
    }
  }

  @override
  void dispose() {
    _search.dispose();
    _cover.onTurn = null;
    _leaves.dispose();
    super.dispose();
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
          if (!_isTinyAsrSource || tinyAsrModelForLanguage(code) != null) code,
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
    final preferred = _isTinyAsrSource
        ? [...tinyAsrPriorityLanguages, ..._used, ..._common, ...rest]
        : [..._used, ..._common, ...rest];
    return {
      for (final code in preferred)
        if (all.contains(code)) code,
    }.toList();
  }

  List<String> _filteredEntries(AppModel app) {
    final query = _search.text;
    if (!_isTinyAsrSource || query.trim().isEmpty) {
      return _allEntries;
    }
    return [
      for (final code in _allEntries)
        if (matchesLanguageQuery(code, app.text, query)) code,
    ];
  }

  Future<void> _pick(String code) async {
    final app = context.app;
    if (_hinting) {
      final hints = [...app.core.settings.list(_hints)];
      hints.contains(code) ? hints.remove(code) : hints.add(code);
      await widget.choosing.write({_hints: hints});
      return;
    }
    if (_isTinyAsrSource && code.isNotEmpty) {
      final entry = tinyAsrEntryForLanguage(app.core.models.value, code);
      final installed = entry?.status == 'installed';
      unawaited(widget.choosing.write({_field: code}));
      setState(() => _pendingDownloadCode = installed ? null : code);
      if (!installed) {
        return;
      }
      await Future<void>.delayed(const Duration(milliseconds: 190));
      app.nav.close(page: widget.page);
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

  String _tinyAsrNote(AppModel app, ModelEntry? entry) {
    if (entry == null) {
      return '';
    }
    final text = app.text;
    final size = fileSize(entry.sizeBytes);
    final percent = entry.progressPercent;
    if (percent != null ||
        const {'downloading', 'importing', 'deleting'}.contains(entry.status)) {
      return text('model_assets.status.${entry.status}', {
        'percent': percent ?? 0,
      });
    }
    final status = switch (entry.status) {
      'installed' => text('model_assets.status.installed'),
      'invalid' => text('model_assets.status.invalid'),
      _ => text('model_assets.status.missing'),
    };
    return '$status · $size';
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: Listenable.merge([widget.choosing, context.app.core.models]),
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
    final entries = _filteredEntries(app);
    final tinyMode = _isTinyAsrSource;
    final bannerCode = tinyMode
        ? (_pendingDownloadCode ?? (chosen.isNotEmpty && chosen != 'auto' ? chosen : null))
        : null;
    final bannerEntry = bannerCode == null
        ? null
        : tinyAsrEntryForLanguage(app.core.models.value, bannerCode);
    final showBanner =
        tinyMode &&
        bannerCode != null &&
        bannerEntry != null &&
        bannerEntry.status != 'installed';
    final head = _headHeight(showBanner);
    final pitch = (_leaf - head) / _rows;
    final step = pitch * _rows;
    if ((_leaves.step - step).abs() > 0.01) {
      final leaf = _leaves.hasClients
          ? math.max(0, (_leaves.position.pixels / _leaves.step).round())
          : 0;
      final previous = _leaves;
      _leaves = LeafController(step: step, leaf: leaf);
      _cover.onTurn = _leaves.turn;
      WidgetsBinding.instance.addPostFrameCallback((_) => previous.dispose());
    }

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

    final lines = math.max(1, (entries.length / _columns).ceil());
    final leaves = math.max(1, (lines / _rows).ceil());
    final searchTop = _source ? 126.0 : 0.0;
    final bannerTop = searchTop + 72.0;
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
              if (tinyMode)
                Positioned(
                  left: 0,
                  right: 0,
                  top: searchTop,
                  child: Well(
                    height: 58,
                    padding: const EdgeInsets.fromLTRB(22, 4, 14, 0),
                    child: Row(
                      children: [
                        Expanded(
                          child: Entry(
                            controller: _search,
                            size: 24,
                            hintSize: 22,
                            hint: text('language.search_placeholder'),
                            onChanged: (_) => setState(() {
                              if (_leaves.hasClients) {
                                _leaves.jumpTo(0);
                              }
                            }),
                          ),
                        ),
                        if (_search.text.isNotEmpty)
                          WordButton(
                            label: text('model_assets.action.cancel'),
                            onTap: () {
                              _search.clear();
                              setState(() {
                                if (_leaves.hasClients) {
                                  _leaves.jumpTo(0);
                                }
                              });
                            },
                            builder: (context, hover, down) =>
                                const DrawnIcon(Drawn.cross, size: 24),
                          ),
                      ],
                    ),
                  ),
                ),
              if (showBanner)
                Positioned(
                  left: 0,
                  right: 0,
                  top: bannerTop,
                  child: _TinyAsrDownloadBar(
                    languageCode: bannerCode,
                    entry: bannerEntry,
                  ),
                ),
              Positioned.fill(
                left: -_margin,
                right: -_margin,
                top: head - _margin,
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
                          builder: (context, box) => GridView.builder(
                            controller: _leaves,
                            physics: tinyMode
                                ? const ClampingScrollPhysics()
                                : const NeverScrollableScrollPhysics(),
                            clipBehavior: Clip.none,
                            padding: EdgeInsets.fromLTRB(
                              _margin,
                              _margin,
                              _margin,
                              tinyMode
                                  ? 32
                                  : math.max(
                                      0,
                                      box.maxHeight -
                                          _margin +
                                          _gap +
                                          ((leaves - 1) * _rows - lines) *
                                              pitch,
                                    ),
                            ),
                            gridDelegate:
                                SliverGridDelegateWithFixedCrossAxisCount(
                                  crossAxisCount: _columns,
                                  mainAxisExtent: pitch - _gap,
                                  mainAxisSpacing: _gap,
                                  crossAxisSpacing: 20,
                                ),
                            itemCount: entries.length,
                            itemBuilder: (context, at) {
                              final code = entries[at];
                              final option = options[code];
                              final on = _hinting
                                  ? hints.contains(code)
                                  : !_auto && code == chosen;
                              final open = option?.selectable ?? true;
                              final entry = tinyMode && code.isNotEmpty
                                  ? tinyAsrEntryForLanguage(
                                      app.core.models.value,
                                      code,
                                    )
                                  : null;
                              final installed = entry?.status == 'installed';
                              final note = tinyMode
                                  ? _tinyAsrNote(app, entry)
                                  : '';
                              return KeyCap(
                                code.isEmpty
                                    ? text(
                                        'dashboard.language.secondary_target.none',
                                      )
                                    : text.language(code),
                                note: note,
                                depth: 16,
                                height: pitch - _gap,
                                textSize: tinyMode ? 36 : 48,
                                lines: 1,
                                strong: true,
                                on: on,
                                tone: tinyMode
                                    ? (installed
                                          ? KeyTone.tonal
                                          : KeyTone.normal)
                                    : (_used.contains(code)
                                          ? KeyTone.tonal
                                          : KeyTone.normal),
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

class _TinyAsrDownloadBar extends StatelessWidget {
  const _TinyAsrDownloadBar({
    required this.languageCode,
    required this.entry,
  });

  final String languageCode;
  final ModelEntry entry;

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    final text = app.text;
    final tones = Tones.of(context);
    final size = fileSize(entry.sizeBytes);
    final percent = entry.progressPercent;
    final working =
        percent != null ||
        const {'downloading', 'importing', 'deleting'}.contains(entry.status);
    final damaged = entry.status == 'invalid';
    final prompt = working
        ? '${modelName(entry)} · ${text('model_assets.status.${entry.status}', {'percent': percent ?? 0})}'
        : text('language.tinyasr.download_prompt', {
            'model': modelName(entry),
            'size': size,
            'language': text.language(languageCode),
          });
    return SizedBox(
      height: 58,
      child: Row(
        children: [
          Expanded(
            child: FitText(
              prompt,
              size: 21,
              lines: 2,
              height: 1.2,
              color: tones.primary,
            ),
          ),
          const SizedBox(width: 16),
          if (working && entry.canCancel)
            SizedBox(
              width: 150,
              child: KeyCap(
                text('model_assets.action.cancel'),
                size: KeySize.sub,
                height: 46,
                textSize: 20,
                onTap: () => app.run(ModelsCancelCommand(model: entry.id)),
              ),
            )
          else if (!working) ...[
            SizedBox(
              width: 210,
              child: KeyCap(
                damaged
                    ? '${text('model_assets.action.repair')} $size'
                    : '${text('model_assets.action.download')} $size',
                size: KeySize.sub,
                tone: damaged ? KeyTone.warn : KeyTone.hot,
                height: 46,
                textSize: 20,
                enabled: entry.canDownload,
                onTap: entry.canDownload
                    ? () => app.run(ModelsDownloadCommand(model: entry.id))
                    : null,
              ),
            ),
            const SizedBox(width: 10),
            SizedBox(
              width: 170,
              child: KeyCap(
                text('settings.model_assets'),
                size: KeySize.sub,
                height: 46,
                textSize: 20,
                onTap: () => app.nav.open(ModelsCover(model: entry.id)),
              ),
            ),
          ],
        ],
      ),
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
