import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../app/stage.dart';
import '../core/protocol.dart';
import '../covers/readings_cover.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/fonts.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'setting_card.dart';

const _calibration = 'overlay.calibration';
const _size = 'overlay.desktop_size';
const _alpha = 'overlay.background_alpha';
const _swap = 'overlay.swap_caption_languages';
const _translation = 'overlay.translation.enabled';
const _original = 'overlay.peer_original.enabled';

const _settle = Duration(milliseconds: 210);

const captionGold = Color(0xffffd700);

const captionLines = {
  'ko': '오늘 어디 갈래?',
  'ja': '今日どこ行く？',
  'zh-CN': '今天去哪儿？',
  'en': 'Where to today?',
  'ru': 'Куда сегодня?',
};

const _spelled = {
  'ja': [('今日', 'きょう'), ('どこ', ''), ('行', 'い'), ('く？', '')],
  'ko': [('오늘', 'oneul'), (' ', ''), ('어디', 'eodi'), (' ', ''), ('갈래?', 'gallae?')],
  'zh-CN': [('今天', 'jīntiān'), ('去', 'qù'), ('哪儿？', 'nǎr')],
};

const _readings = {
  'ja': 'readings.japanese_furigana',
  'ko': 'readings.korean_romanization',
  'zh-CN': 'readings.mandarin_pinyin',
};

class OverlayScreen extends StatefulWidget {
  const OverlayScreen({super.key});

  @override
  State<OverlayScreen> createState() => _OverlayScreenState();
}

class _OverlayScreenState extends State<OverlayScreen> {
  static const _home = {
    'anchor': 'head_locked',
    'distance': 1.1,
    'offset_x': 0.0,
    'offset_y': -.45,
    'text_scale': 1.0,
  };

  final _placed = ValueNotifier<Offset?>(null);
  Offset _grab = Offset.zero;
  Offset _from = Offset.zero;
  bool _sending = false;
  bool _leaping = false;

  @override
  void initState() {
    super.initState();
    unawaited(loadCaptionFonts());
  }

  @override
  void dispose() {
    _placed.dispose();
    super.dispose();
  }

  late final AppModel _app = context.app;

  Map<String, Object?> get _place => {
    ..._home,
    ..._app.core.settings.map(_calibration),
  };

  void _setPlace(Map<String, Object?> changes) =>
      _app.change({_calibration: {..._place, ...changes}});

  Offset _offset() => Offset(
    (_place['offset_x']! as num).toDouble(),
    (_place['offset_y']! as num).toDouble(),
  );

  void _dragStart(DragStartDetails details) {
    _grab = details.localPosition;
    _from = _offset();
    _placed.value = _from;
    setState(() {});
    unawaited(
      _app.core.run(
        const OverlayCalibrateCommand(
          action: OverlayCalibrateCommandAction.begin,
        ),
      ),
    );
  }

  void _dragUpdate(DragUpdateDetails details) {
    final by = details.localPosition - _grab;
    double snap(double value, double low, double high) =>
        (value.clamp(low, high) * 20).round() / 20;
    final next = Offset(
      snap(_from.dx + by.dx / 210, -1, 1),
      snap(_from.dy - by.dy / 300, -1, .6),
    );
    if (next != _placed.value) {
      _placed.value = next;
      unawaited(_show());
    }
  }

  Future<void> _show() async {
    if (_sending) {
      return;
    }
    _sending = true;
    var shown = _from;
    while (mounted && _placed.value != null && _placed.value != shown) {
      final next = _placed.value!;
      for (final (field, value, old) in [
        (OverlayCalibrateCommandField.offsetX, next.dx, shown.dx),
        (OverlayCalibrateCommandField.offsetY, next.dy, shown.dy),
      ]) {
        if (value != old) {
          await _app.core.run(
            OverlayCalibrateCommand(
              action: OverlayCalibrateCommandAction.change,
              field: field,
              value: value,
            ),
          );
        }
      }
      shown = next;
    }
    _sending = false;
  }

  Future<void> _dragEnd() async {
    final app = _app;
    final placed = _placed.value;
    if (placed == null) {
      return;
    }
    if (placed != _from) {
      app.nav.setFold(null);
      final change = app.change({
        _calibration: {
          ..._place,
          'offset_x': placed.dx,
          'offset_y': placed.dy,
        },
      });
      _placed.value = null;
      setState(() {});
      await change;
    } else {
      _placed.value = null;
      setState(() {});
    }
    await app.core.run(
      const OverlayCalibrateCommand(
        action: OverlayCalibrateCommandAction.cancel,
      ),
    );
  }

  void _reset(bool desktop) {
    if (desktop) {
      unawaited(_app.run(const OverlayPositionResetCommand()));
      return;
    }
    setState(() => _leaping = true);
    _setPlace(_home);
    Timer(Time.move, () {
      if (mounted) {
        setState(() => _leaping = false);
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    return ListenableBuilder(
      listenable: Listenable.merge([
        app.live,
        app.nav,
        app.core.captions,
        app.core.dashboard,
      ]),
      builder: (context, _) {
        final desktop = app.core.settings['overlay.mode'] == 'desktop';
        final open = app.nav.fold ?? 'place';
        final names = {
          'mode': app.text('settings.overlay.card.mode'),
          'text': app.text('settings.overlay.card.text'),
          'place': app.text('settings.overlay.card.position'),
        };
        var top = 0.0;
        final folds = <PanelSpec>[];
        for (final MapEntry(key: id, value: name) in names.entries) {
          final unfolded = id == open;
          final height = unfolded ? 441.0 : 108.0;
          folds.add(
            PanelSpec(
              id: id,
              box: Rect.fromLTWH(496, top, 608, unfolded ? height : height - 12),
              color: unfolded ? Tones.of(context).surface : null,
              child: unfolded
                  ? _open(context, app, id, name, desktop)
                  : _shut(context, app, id, name, desktop),
            ),
          );
          top += height + 16;
        }
        return Board(
          panels: [
            PanelSpec(
              id: 'scene',
              box: const Rect.fromLTWH(0, 0, 480, 689),
              color: Tones.of(context).surface,
              clip: true,
              child: _scene(context, app, desktop),
            ),
            ...folds,
          ],
        );
      },
    );
  }

  Widget _shut(
    BuildContext context,
    AppModel app,
    String id,
    String name,
    bool desktop,
  ) => Slab(
    kind: tileKind(context, depth: 12),
    label: name,
    onTap: () => app.nav.setFold(id),
    child: Padding(
      padding: const EdgeInsets.symmetric(horizontal: 30),
      child: Row(
        children: [
          FitText(name, size: 38),
          const SizedBox(width: 24),
          Expanded(
            child: Opacity(
              opacity: .85,
              child: FitText(
                _brief(app, id, desktop),
                size: 26,
                align: TextAlign.end,
              ),
            ),
          ),
        ],
      ),
    ),
  );

  String _brief(AppModel app, String id, bool desktop) {
    String chosen(String field) => switch (app.core.chosen(field)) {
      null => '',
      final option => app.text.option(option),
    };
    return switch (id) {
      'mode' => chosen('overlay.mode'),
      'text' when desktop => app.text(
        app.core.settings.flag(_translation)
            ? 'settings.overlay.show_translation'
            : 'settings.overlay.show_peer_original',
      ),
      'text' => _scaleName(app),
      _ when desktop => '${chosen(_size)}  ${_clear(app)}',
      _ => [
        for (final key in const ['distance', 'offset_x', 'offset_y'])
          _fixed(_place[key]! as num),
      ].join('  '),
    };
  }

  static String _fixed(num value) =>
      '${value < 0 && value.abs() >= .005 ? '−' : ''}'
      '${value.abs().toStringAsFixed(2)}';

  static String _clear(AppModel app) =>
      '${((1 - app.core.settings.number(_alpha)) * 100).round()}%';

  List<Map<String, Object?>> _scales(AppModel app) => [
    for (final item in app.core.choices.value?.calibration.textScales ?? const [])
      {'value': item.value, 'label': item.label},
  ]..sort((a, b) => (a['value']! as num).compareTo(b['value']! as num));

  int _scaleAt(AppModel app) {
    final now = (_place['text_scale']! as num).toDouble();
    final scales = _scales(app);
    var best = 0;
    for (final (index, item) in scales.indexed) {
      if (((item['value']! as num) - now).abs() <
          ((scales[best]['value']! as num) - now).abs()) {
        best = index;
      }
    }
    return best;
  }

  String _scaleName(AppModel app) {
    final scales = _scales(app);
    return scales.isEmpty
        ? ''
        : app.text.message(scales[_scaleAt(app)]['label']! as Message);
  }

  Widget _open(
    BuildContext context,
    AppModel app,
    String id,
    String name,
    bool desktop,
  ) => GestureDetector(
    behavior: HitTestBehavior.opaque,
    onTap: () {},
    child: Stack(
      children: [
        Positioned(
          left: 30,
          right: 110,
          top: 16.4,
          child: FitText(name, size: 38, height: 1.5),
        ),
        if (id == 'place')
          Positioned(
            right: 22,
            top: 18,
            child: RoundKey(
              Drawn.fresh,
              iconSize: 28,
              size: 56,
              depth: 7,
              label: app.text('settings.overlay.position_reset.vr.title'),
              onTap: () => _reset(desktop),
            ),
          ),
        Positioned(
          left: 28,
          right: 28,
          bottom: 30,
          child: EnterScope(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              mainAxisSize: MainAxisSize.min,
              children: [
                for (final (index, row) in switch (id) {
                  'mode' => _modes(app),
                  'text' => _texts(app, desktop),
                  _ => _places(app, desktop),
                }.indexed) ...[
                  if (index > 0) const SizedBox(height: 20),
                  row,
                ],
              ],
            ),
          ),
        ),
      ],
    ),
  );

  List<Widget> _modes(AppModel app) => [
    for (final option
        in app.core.rule('overlay.mode')?.options ?? const <Option>[])
      KeyCap(
        app.text.option(option),
        size: KeySize.middle,
        on: option.value == app.core.settings['overlay.mode'],
        onTap: () => app.change({'overlay.mode': option.value}),
      ),
  ];

  List<Widget> _texts(AppModel app, bool desktop) {
    final read = [
      for (final (field, _, _) in readingFields)
        if (app.core.settings.flag(field)) field,
    ];
    final scales = _scales(app);
    return [
      if (!desktop)
        _WordKey(
          label: app.text('settings.overlay.calibration.text_scale'),
          value: _scaleName(app),
          onTap: () => _setPlace({
            'text_scale':
                scales[(_scaleAt(app) + 1) % scales.length]['value'],
          }),
        ),
      const ToggleKey(
        _translation,
        'settings.overlay.show_translation',
        height: 62,
      ),
      const ToggleKey(
        _original,
        'settings.overlay.show_peer_original',
        height: 62,
      ),
      _WordKey(
        label: app.text('settings.readings'),
        value: switch (read) {
          [] => '',
          [final only] => app.text('settings.$only'),
          _ => app.text('settings.readings.count', {'count': read.length}),
        },
        on: read.isNotEmpty,
        onTap: () => app.nav.open(ReadingsCover()),
      ),
      if (desktop)
        const ToggleKey(
          _swap,
          'settings.overlay.desktop.swap_caption_languages.title',
          height: 62,
        ),
    ];
  }

  List<Widget> _places(AppModel app, bool desktop) {
    final text = app.text;
    if (desktop) {
      final sizes = [
        ...?app.core.rule(_size)?.options,
      ].reversed.toList();
      final at = sizes.indexWhere(
        (item) => item.value == app.core.settings[_size],
      );
      final captions = app.core.captions.value;
      return [
        NumberRow(
          label: text('settings.overlay.desktop.size.title'),
          value: at < 0 ? '' : text.option(sizes[at]),
          onStep: (by) {
            final next = at + by;
            if (next < 0 || next >= sizes.length) {
              return false;
            }
            app.change({_size: sizes[next].value});
            return true;
          },
        ),
        NumberRow(
          label: text('settings.overlay.desktop.background_alpha.title'),
          value: _clear(app),
          onStep: (by) {
            final now = app.core.settings.number(_alpha);
            final next = ((now * 10).round() - by) / 10;
            if (next < 0 || next > 1) {
              return false;
            }
            app.change({_alpha: next});
            return true;
          },
        ),
        Duo(
          first: text('settings.overlay.desktop.lock.value.move'),
          second: text('settings.overlay.desktop.lock.value.locked'),
          value: captions?.locked ?? false,
          onChanged: captions?.canLock ?? false
              ? (value) => app.recorded(
                  () => app.core.run(OverlayLockCommand(locked: value)),
                )
              : null,
        ),
      ];
    }
    final limits = app.core.choices.value?.calibration;
    NumberRow number(String key, String label, [double? low, double? high]) =>
        NumberRow(
          label: text(label),
          value: _fixed(_place[key]! as num),
          live: _placed.value == null
              ? null
              : _placed,
          read: (placed) =>
              _fixed(key == 'offset_x' ? placed.dx : placed.dy),
          onStep: (by) {
            final step = limits?.offsetStep ?? .05;
            final now = (_place[key]! as num).toDouble();
            final next =
                ((now + by * step) * 100).roundToDouble() / 100;
            if ((low != null && next < low - 1e-9) ||
                (high != null && next > high + 1e-9)) {
              return false;
            }
            _setPlace({key: next});
            return true;
          },
        );
    return [
      number(
        'distance',
        'settings.overlay.calibration.distance',
        limits?.distance.minimum,
        limits?.distance.maximum,
      ),
      number('offset_x', 'settings.overlay.calibration.offset_x'),
      number('offset_y', 'settings.overlay.calibration.offset_y'),
      Duo(
        first: text('settings.overlay.calibration.anchor.head_locked'),
        second: text('settings.overlay.calibration.anchor.spatial_locked'),
        value: _place['anchor'] == 'spatial_locked',
        onChanged: (value) =>
            _setPlace({'anchor': value ? 'spatial_locked' : 'head_locked'}),
      ),
    ];
  }

  Widget _scene(BuildContext context, AppModel app, bool desktop) {
    final tones = Tones.of(context);
    final settings = app.core.settings;
    final own = app.text.locale;
    final other = own == 'ja' ? 'ko' : 'ja';
    final lines = settings.flag(_translation)
        ? [own, if (settings.flag(_original)) other]
        : [other];
    if (desktop && settings.flag(_swap)) {
      lines.setAll(0, lines.reversed.toList());
    }
    final sizes = [...?app.core.rule(_size)?.options].reversed.toList();
    final at = sizes.indexWhere((item) => item.value == settings[_size]);
    final distance = (_place['distance']! as num).toDouble();
    final scale = desktop
        ? .44 * const [20, 29, 35, 41, 50, 56][at < 0 ? 3 : math.min(at, 5)] / 41
        : .62 / distance * (_place['text_scale']! as num);
    final caption = AnimatedScale(
      duration: _leaping ? Time.move : _settle,
      curve: Curve$.back,
      scale: scale,
      child: CaptionPreview(
        lines: lines,
        read: {
          for (final MapEntry(:key, :value) in _readings.entries)
            if (settings.flag(value)) key,
        },
        box: desktop ? settings.number(_alpha) : null,
      ),
    );
    return Stack(
      clipBehavior: Clip.none,
      children: [
        Positioned.fill(child: CustomPaint(painter: _Scene(tones, desktop))),
        if (desktop)
          Positioned(
            left: 240 - 1000,
            top: 330 - 200,
            width: 2000,
            height: 400,
            child: Center(child: caption),
          )
        else
          ValueListenableBuilder(
            valueListenable: _placed,
            builder: (context, placed, child) {
              final offset = placed ?? _offset();
              return AnimatedPositioned(
                duration: placed != null
                    ? Duration.zero
                    : _leaping
                    ? Time.move
                    : _settle,
                curve: Curve$.back,
                left: 240 + offset.dx * 210 - 1000,
                top: 290 - offset.dy * 300 - 200,
                width: 2000,
                height: 400,
                child: child!,
              );
            },
            child: Center(
              child: MouseRegion(
                cursor: _placed.value == null
                    ? SystemMouseCursors.grab
                    : SystemMouseCursors.grabbing,
                child: Listener(
                  child: GestureDetector(
                    behavior: HitTestBehavior.opaque,
                    onTap: () {},
                    onPanStart: _dragStart,
                    onPanUpdate: _dragUpdate,
                    onPanEnd: (_) => _dragEnd(),
                    onPanCancel: _dragEnd,
                    child: caption,
                  ),
                ),
              ),
            ),
          ),
        Positioned(left: 24, right: 24, bottom: 28, child: _trouble(app)),
      ],
    );
  }

  Widget _trouble(AppModel app) {
    final recovery = app.core.captions.value?.recovery;
    final tile = app.core.dashboard.value?.captions;
    final failed = recovery != null || tile?.state == TileState.warning;
    final message = recovery?.message ?? tile?.message;
    if (!failed || message == null) {
      return const SizedBox.shrink();
    }
    return Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        FitText(
          app.text.message(message),
          size: 26,
          lines: 4,
          height: 1.3,
          align: TextAlign.center,
          color: Tones.of(context).primary,
        ),
        const SizedBox(height: 18),
        KeyCap(
          recovery == null
              ? app.text('settings.overlay.desktop.recovery.action.retry')
              : app.text.message(recovery.label),
          size: KeySize.middle,
          tone: KeyTone.warn,
          onTap: () => app.run(const OverlaySetCommand(enabled: true)),
        ),
      ],
    );
  }
}

class _WordKey extends StatelessWidget {
  const _WordKey({
    required this.label,
    required this.value,
    required this.onTap,
    this.on = false,
  });

  final String label;
  final String value;
  final VoidCallback onTap;
  final bool on;

  @override
  Widget build(BuildContext context) => Enter(
    kind: EnterKind.key,
    child: Slab(
      kind: keyKind(context, depth: 8),
      height: 62,
      on: on,
      label: '$label $value',
      onTap: onTap,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 20),
        child: Builder(
          builder: (context) => FittedBox(
            fit: BoxFit.scaleDown,
            child: Row(
              children: [
                FitText(label, size: 26, height: 1.12),
                if (value.isNotEmpty) ...[
                  const SizedBox(width: 13),
                  FitText(
                    value,
                    size: 26,
                    height: 1.12,
                    color: on ? null : Tones.of(context).on,
                  ),
                ],
              ],
            ),
          ),
        ),
      ),
    ),
  );
}

class NumberRow extends StatefulWidget {
  const NumberRow({
    super.key,
    required this.label,
    required this.value,
    required this.onStep,
    this.live,
    this.read,
  });

  final String label;
  final String value;
  final bool Function(int by) onStep;
  final ValueNotifier<Offset?>? live;
  final String Function(Offset placed)? read;

  @override
  State<NumberRow> createState() => _NumberRowState();
}

class _NumberRowState extends State<NumberRow>
    with SingleTickerProviderStateMixin {
  final _refused = ValueNotifier(0);
  late final _roll = AnimationController(
    vsync: this,
    duration: _settle,
    value: 1,
  );
  int _direction = 1;

  @override
  void didUpdateWidget(NumberRow old) {
    super.didUpdateWidget(old);
    if (old.value != widget.value && widget.live == null && old.live == null) {
      _roll.forward(from: 0);
    }
  }

  @override
  void dispose() {
    _refused.dispose();
    _roll.dispose();
    super.dispose();
  }

  void _step(int by) {
    _direction = by;
    if (!widget.onStep(by)) {
      _refused.value++;
    }
  }

  @override
  Widget build(BuildContext context) {
    final wordy = const {
      'ru',
      'en',
      'ja',
    }.contains(context.app.text.locale);
    final size = wordy ? 38.0 : 50.0;
    Widget value(String text) => FitText(
      text,
      size: size,
      height: 1,
      align: TextAlign.center,
      color: Tones.of(context).on,
    );
    return Enter(
      kind: EnterKind.item,
      child: ShakeOn(
        signal: _refused,
        child: SizedBox(
          height: 66,
          child: Row(
            children: [
              Expanded(
                child: Padding(
                  padding: const EdgeInsets.only(right: 10),
                  child: FitText(
                    widget.label,
                    size: 30,
                    color: Tones.of(context).label,
                  ),
                ),
              ),
              _StepKey(icon: Icons$.minus, onTap: () => _step(-1)),
              SizedBox(
                width: 160,
                child: switch (widget.live) {
                  final live? => ValueListenableBuilder(
                    valueListenable: live,
                    builder: (context, placed, _) => value(
                      placed == null ? widget.value : widget.read!(placed),
                    ),
                  ),
                  null => AnimatedBuilder(
                    animation: _roll,
                    child: value(widget.value),
                    builder: (context, child) {
                      final at = Curve$.cubic.transform(_roll.value);
                      return Opacity(
                        opacity: at.clamp(0, 1),
                        child: Transform.translate(
                          offset: Offset(0, _direction * .35 * size * (1 - at)),
                          child: child,
                        ),
                      );
                    },
                  ),
                },
              ),
              _StepKey(icon: Icons$.plus, onTap: () => _step(1)),
            ],
          ),
        ),
      ),
    );
  }
}

class _StepKey extends StatelessWidget {
  const _StepKey({required this.icon, required this.onTap});

  final IconData icon;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => SizedBox(
    width: 88,
    child: Slab(
      kind: keyKind(context, depth: 8),
      height: 56,
      onTap: onTap,
      child: Center(child: Glyph(icon, size: 32)),
    ),
  );
}

class CaptionPreview extends StatelessWidget {
  const CaptionPreview({
    super.key,
    required this.lines,
    required this.read,
    this.box,
  });

  final List<String> lines;
  final Set<String> read;
  final double? box;

  @override
  Widget build(BuildContext context) {
    const size = 76.0;
    final spelled = lines.any(read.contains);
    final body = Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        _Line(
          language: lines.first,
          read: read.contains(lines.first),
          size: spelled ? size * .9 : size,
          readingShare: .596,
          readingHeight: 1.25,
          height: 1.136,
          outlined: box == null,
        ),
        if (lines.length > 1) ...[
          SizedBox(height: size * .62 * (box == null ? .366 : .2)),
          _Line(
            language: lines[1],
            read: read.contains(lines[1]),
            size: size * .62,
            readingShare: .72,
            readingHeight: 1.25,
            height: 1.27,
            outlined: box == null,
          ),
        ],
      ],
    );
    return switch (box) {
      null => body,
      final alpha => AnimatedContainer(
        duration: _settle,
        padding: const EdgeInsets.symmetric(
          vertical: size * .244,
          horizontal: size * .537,
        ),
        decoration: BoxDecoration(
          color: const Color(0xff000000).withValues(alpha: alpha),
          borderRadius: BorderRadius.circular(size * .39),
        ),
        child: body,
      ),
    };
  }
}

class _Line extends StatelessWidget {
  const _Line({
    required this.language,
    required this.read,
    required this.size,
    required this.readingShare,
    required this.readingHeight,
    required this.height,
    required this.outlined,
  });

  final String language;
  final bool read;
  final double size;
  final double readingShare;
  final double readingHeight;
  final double height;
  final bool outlined;

  @override
  Widget build(BuildContext context) {
    final spelled = read ? _spelled[language] : null;
    if (spelled == null) {
      return _outlined(captionLines[language]!, size, height);
    }
    return Row(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.end,
      children: [
        for (final (word, reading) in spelled)
          Column(
            mainAxisSize: MainAxisSize.min,
            children: [
              if (reading.isNotEmpty)
                _outlined(reading, size * readingShare, readingHeight),
              _outlined(word, size, height),
            ],
          ),
      ],
    );
  }

  Widget _outlined(String text, double size, double height) {
    final style = captionTextStyle(size, height: height);
    final fill = Text(
      text,
      softWrap: false,
      style: style.copyWith(color: captionGold),
    );
    return outlined
        ? Stack(
            children: [
              Text(
                text,
                softWrap: false,
                style: style.copyWith(
                  foreground: Paint()
                    ..style = PaintingStyle.stroke
                    ..strokeWidth = 76 * .076
                    ..color = const Color(0xff000000),
                ),
              ),
              fill,
            ],
          )
        : fill;
  }
}

class _Scene extends CustomPainter {
  const _Scene(this.tones, this.desktop);

  final Tones tones;
  final bool desktop;

  static final _stand = svgPath('M508 384H596L612 436H492Z');

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint();
    if (!desktop) {
      paint.color = tones.tonal;
      canvas.drawRect(const Rect.fromLTWH(0, 292, 480, 397), paint);
      paint.color = tones.skin;
      canvas.drawArc(
        Rect.fromCircle(center: const Offset(240, 292), radius: 156),
        math.pi,
        math.pi,
        true,
        paint,
      );
      return;
    }
    paint.color = tones.skin;
    canvas
      ..save()
      ..translate(-312, 70)
      ..drawRRect(
        RRect.fromLTRBR(262, 36, 842, 386, const Radius.circular(28)),
        paint,
      )
      ..drawPath(_stand, paint)
      ..drawRRect(
        RRect.fromLTRBR(440, 430, 664, 452, const Radius.circular(11)),
        paint,
      )
      ..restore();
  }

  @override
  bool shouldRepaint(_Scene old) =>
      old.tones != tones || old.desktop != desktop;
}
