import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../app/nav.dart';
import '../app/stage.dart';
import '../app/toasts.dart';
import '../core/protocol.dart';
import '../covers/readings_cover.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/fonts.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/press.dart';
import '../ui/reverted.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'caption_preview.dart';
import 'setting_card.dart';

const _calibration = 'overlay.calibration';
const _size = 'overlay.desktop_size';
const _alpha = 'overlay.background_alpha';
const _swap = 'overlay.swap_caption_languages';
const _translation = 'overlay.translation.enabled';
const _original = 'overlay.peer_original.enabled';

const _settle = Duration(milliseconds: 210);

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
  final _late = <String, Duration>{};

  @override
  void initState() {
    super.initState();
    unawaited(loadCaptionFonts());
  }

  @override
  void dispose() {
    unawaited(_settleDrag());
    _placed.dispose();
    super.dispose();
  }

  late final AppModel _app = context.app;

  Map<String, Object?> get _place => {
    ..._home,
    ..._app.core.settings.map(_calibration),
  };

  void _setPlace(Map<String, Object?> changes) => _app.change({
    _calibration: {..._place, ...changes},
  });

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
      snap(
        _from.dx + by.dx / 210,
        math.min(-1, _from.dx),
        math.max(1, _from.dx),
      ),
      snap(
        _from.dy - by.dy / 300,
        math.min(-1, _from.dy),
        math.max(.6, _from.dy),
      ),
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
    if (_placed.value == null) {
      return;
    }
    if (_placed.value != _from) {
      _app.nav.setFold(null);
    }
    final settled = _settleDrag();
    _placed.value = null;
    setState(() {});
    await settled;
  }

  Future<void> _settleDrag() async {
    final placed = _placed.value;
    if (placed == null) {
      return;
    }
    if (placed != _from) {
      await _app.change(
        {
          _calibration: {
            ..._place,
            'offset_x': placed.dx,
            'offset_y': placed.dy,
          },
        },
        view: (Place.overlay, 0),
      );
    }
    await _app.core.run(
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
    setState(() {
      _leaping = true;
      _late.clear();
      for (final key in const ['distance', 'offset_x', 'offset_y']) {
        if (_place[key] != _home[key]) {
          _late[key] = Duration(milliseconds: 67 * _late.length);
        }
      }
    });
    _setPlace(_home);
    Timer(Time.move, () {
      if (mounted) {
        setState(() {
          _leaping = false;
          _late.clear();
        });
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
              box: Rect.fromLTWH(
                496,
                top,
                608,
                unfolded ? height : height - 12,
              ),
              live: true,
              child: _Fold(
                name: name,
                brief: _brief(app, id, desktop),
                onOpen: () => app.nav.setFold(id),
                child: unfolded ? _open(app, id, name, desktop) : null,
              ),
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
            : app.core.settings.flag(_original)
            ? 'settings.overlay.show_peer_original'
            : 'settings.option.off',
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
    for (final item
        in app.core.choices.value?.calibration.textScales ?? const [])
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

  Widget _open(AppModel app, String id, String name, bool desktop) =>
      GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: () {},
        child: Stack(
          children: [
            Positioned(
              left: 30,
              right: 110,
              top: 24,
              child: FitText(name, size: 38, height: 1.1),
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
                fromPress: app.nav.fold == null,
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
      Reverted(
        fields: const {'overlay.mode'},
        child: KeyCap(
          app.text.option(option),
          size: KeySize.middle,
          on: option.value == app.core.settings['overlay.mode'],
          onTap: () => app.change({'overlay.mode': option.value}),
        ),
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
            'text_scale': scales[(_scaleAt(app) + 1) % scales.length]['value'],
          }),
        ),
      const ToggleKey(_translation, 'settings.overlay.show_translation'),
      const ToggleKey(_original, 'settings.overlay.show_peer_original'),
      Reverted(
        fields: {for (final (field, _, _) in readingFields) field},
        child: _WordKey(
          label: app.text('settings.readings'),
          value: switch (read) {
            [] => '',
            [final only] => app.text('settings.$only'),
            _ => app.text('settings.readings.count', {'count': read.length}),
          },
          on: read.isNotEmpty,
          onTap: () => app.nav.open(ReadingsCover()),
        ),
      ),
      if (desktop)
        const ToggleKey(
          _swap,
          'settings.overlay.desktop.swap_caption_languages.title',
        ),
    ];
  }

  List<Widget> _places(AppModel app, bool desktop) {
    final text = app.text;
    if (desktop) {
      final sizes = [...?app.core.rule(_size)?.options].reversed.toList();
      final at = sizes.indexWhere(
        (item) => item.value == app.core.settings[_size],
      );
      final captions = app.core.captions.value;
      return [
        Reverted(
          fields: const {_size},
          child: NumberRow(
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
        ),
        Reverted(
          fields: const {_alpha},
          child: NumberRow(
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
        ),
        Reverted(
          fields: const {'captions.locked'},
          child: Duo(
            first: text('settings.overlay.desktop.lock.value.move'),
            second: text('settings.overlay.desktop.lock.value.locked'),
            value: captions?.locked ?? false,
            onChanged: captions?.canLock ?? false
                ? (value) => app.recorded(
                    () => app.core.run(OverlayLockCommand(locked: value)),
                  )
                : null,
            onBlocked: () =>
                app.say('availability.captions_off', tone: ToastTone.warn),
          ),
        ),
      ];
    }
    final limits = app.core.choices.value?.calibration;
    NumberRow number(String key, String label, [double? low, double? high]) =>
        NumberRow(
          label: text(label),
          value: _fixed(_place[key]! as num),
          live: _placed.value == null || !key.startsWith('offset')
              ? null
              : _placed,
          read: (placed) => _fixed(key == 'offset_x' ? placed.dx : placed.dy),
          delay: _late[key] ?? Duration.zero,
          onStep: (by) {
            final step = limits?.offsetStep ?? .05;
            final now = (_place[key]! as num).toDouble();
            final next = ((now + by * step) * 100).roundToDouble() / 100;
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
        ? 33.44 /
              DesktopCaption.textSize *
              const [20, 29, 35, 41, 50, 56][at < 0 ? 3 : math.min(at, 5)] /
              DesktopCaption.textSize
        : .62 / distance * (_place['text_scale']! as num);
    final read = {
      for (final MapEntry(:key, :value) in _readings.entries)
        if (settings.flag(value)) key,
    };
    final headset = HeadsetCaption(lines: lines, read: read);
    final half = (desktop ? DesktopCaption.height : headset.height) * scale / 2;
    final caption = AnimatedScale(
      duration: _leaping ? Time.move : _settle,
      curve: Curve$.back,
      scale: scale,
      child: desktop
          ? TweenAnimationBuilder(
              duration: _settle,
              tween: Tween(end: settings.number(_alpha)),
              builder: (context, opacity, _) => DesktopCaption(
                lines: lines,
                read: read,
                opacity: opacity,
                widest: 448 / scale,
              ),
            )
          : headset,
    );
    return Stack(
      clipBehavior: Clip.none,
      children: [
        Positioned.fill(child: CustomPaint(painter: _Scene(tones, desktop))),
        if (desktop)
          Positioned(
            left: 240 - 1000,
            top: _screenY - 200,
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
                top: _seenY(offset) - 200,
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
        if (_trouble(app) case final trouble?)
          Positioned.fill(
            child: Padding(
              padding: const EdgeInsets.all(12),
              child: ValueListenableBuilder(
                valueListenable: _placed,
                child: trouble,
                builder: (context, placed, trouble) {
                  final at = desktop ? _screenY : _seenY(placed ?? _offset());
                  final above = at - half - 32;
                  final below = 689 - at - half - 32;
                  final over = above > below;
                  return AnimatedSwitcher(
                    duration: Time.hover,
                    child: Align(
                      key: ValueKey(over),
                      alignment: over
                          ? Alignment.topCenter
                          : Alignment.bottomCenter,
                      child: ConstrainedBox(
                        constraints: BoxConstraints(
                          maxHeight: math.max(above, below),
                        ),
                        child: trouble,
                      ),
                    ),
                  );
                },
              ),
            ),
          ),
      ],
    );
  }

  static const _screenY = 330.0;

  static double _seenY(Offset offset) => 290 - offset.dy * 300;

  Widget? _trouble(AppModel app) {
    final recovery = app.core.captions.value?.recovery;
    final tile = app.core.dashboard.value?.captions;
    final failed = recovery != null || tile?.state == TileState.warning;
    final message = recovery?.message ?? tile?.message;
    if (!failed || message == null) {
      return null;
    }
    return Container(
      padding: const EdgeInsets.fromLTRB(16, 12, 16, 22),
      decoration: BoxDecoration(
        color: Tones.of(context).surface,
        borderRadius: BorderRadius.circular(18),
      ),
      child: Column(
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Flexible(
            child: FitText(
              app.text.message(message),
              size: 26,
              lines: 4,
              height: 1.3,
              align: TextAlign.center,
              color: Tones.of(context).primary,
            ),
          ),
          const SizedBox(height: 18),
          Row(
            children: [
              Expanded(
                child: KeyCap(
                  recovery == null
                      ? app.text(
                          'settings.overlay.desktop.recovery.action.retry',
                        )
                      : app.text.message(recovery.label),
                  size: KeySize.middle,
                  tone: KeyTone.warn,
                  onTap: () => app.run(const OverlaySetCommand(enabled: true)),
                ),
              ),
              const SizedBox(width: 24),
              FlatWord(
                app.text(
                  'settings.overlay.desktop.recovery.action.view_details',
                ),
                onTap: () => app.askAbout(
                  app.text.message(tile?.message ?? message),
                  null,
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}

class _Fold extends StatefulWidget {
  const _Fold({
    required this.name,
    required this.brief,
    required this.onOpen,
    required this.child,
  });

  final String name;
  final String brief;
  final VoidCallback onOpen;
  final Widget? child;

  @override
  State<_Fold> createState() => _FoldState();
}

class _FoldState extends State<_Fold> {
  static final _corners = BorderRadius.circular(panelRadius);

  final _face = GlobalKey();

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    final kind = tileKind(context, depth: 12);
    if (widget.child case final child?) {
      return SlabSurface(
        key: _face,
        look: SlabLook(
          lift: 0,
          depth: 0,
          face: tones.surface,
          edge: kind.edge,
          ink: tones.on,
        ),
        radius: _corners,
        child: ClipRRect(borderRadius: _corners, child: child),
      );
    }
    SlabLook look(bool hover, bool down) =>
        kind.look(on: false, hover: hover, down: down);
    return Pressable(
      onTap: widget.onOpen,
      radius: kind.radius,
      face: kind.face,
      label: widget.name,
      lift: (hover, down) => look(hover, down).lift,
      builder: (context, hover, down) => SlabSurface(
        key: _face,
        look: look(hover, down),
        radius: _corners,
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 30),
          child: Row(
            children: [
              FitText(widget.name, size: 38),
              const SizedBox(width: 24),
              Expanded(
                child: Opacity(
                  opacity: .85,
                  child: FitText(widget.brief, size: 26, align: TextAlign.end),
                ),
              ),
            ],
          ),
        ),
      ),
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
      kind: keyKind(context, depth: 9),
      height: 66,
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
                  _Rolling(
                    value,
                    size: 26,
                    color: on ? Ink.of(context) : Tones.of(context).on,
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

class _Rolling extends StatefulWidget {
  const _Rolling(
    this.text, {
    required this.size,
    required this.color,
    this.from,
    this.delay = Duration.zero,
    this.onRoll,
  });

  final String text;
  final double size;
  final Color color;
  final int Function()? from;
  final Duration delay;
  final VoidCallback? onRoll;

  @override
  State<_Rolling> createState() => _RollingState();
}

class _RollingState extends State<_Rolling>
    with SingleTickerProviderStateMixin {
  late final _roll = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 200),
    value: 1,
  );
  late String _shown = widget.text;
  int _from = 1;
  Timer? _due;

  @override
  void didUpdateWidget(_Rolling old) {
    super.didUpdateWidget(old);
    if (old.text == widget.text) {
      return;
    }
    _due?.cancel();
    _from = widget.from?.call() ?? 1;
    if (widget.delay == Duration.zero) {
      _show();
    } else {
      _due = Timer(widget.delay, () => setState(_show));
    }
  }

  void _show() {
    _shown = widget.text;
    _roll.forward(from: 0);
    widget.onRoll?.call();
  }

  @override
  void dispose() {
    _due?.cancel();
    _roll.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => AnimatedBuilder(
    animation: _roll,
    child: _Value(_shown, size: widget.size, color: widget.color),
    builder: (context, child) {
      final at = Curve$.cubic.transform(_roll.value);
      return Opacity(
        opacity: at.clamp(0, 1),
        child: Transform.translate(
          offset: Offset(0, _from * .35 * widget.size * (1 - at)),
          child: child,
        ),
      );
    },
  );
}

class _Value extends StatelessWidget {
  const _Value(this.text, {required this.size, required this.color});

  final String text;
  final double size;
  final Color color;

  @override
  Widget build(BuildContext context) {
    final style = DefaultTextStyle.of(context).style
        .copyWith(fontSize: size, height: 1, color: color);
    return FittedBox(
      fit: BoxFit.scaleDown,
      child: Text(
        text,
        softWrap: false,
        style: style,
        strutStyle: StrutStyle.fromTextStyle(style, forceStrutHeight: true),
      ),
    );
  }
}

class NumberRow extends StatefulWidget {
  const NumberRow({
    super.key,
    required this.label,
    required this.value,
    required this.onStep,
    this.live,
    this.read,
    this.delay = Duration.zero,
  });

  final String label;
  final String value;
  final bool Function(int by) onStep;
  final ValueNotifier<Offset?>? live;
  final String Function(Offset placed)? read;
  final Duration delay;

  @override
  State<NumberRow> createState() => _NumberRowState();
}

class _NumberRowState extends State<NumberRow>
    with SingleTickerProviderStateMixin {
  final _refused = ValueNotifier(0);
  late final _bounce = AnimationController(
    vsync: this,
    duration: Time.move,
    value: 1,
  );
  late final _scale = _bounce.drive(
    Tween(begin: .985, end: 1.0).chain(CurveTween(curve: Curve$.back)),
  );
  int _by = 1;

  @override
  void dispose() {
    _refused.dispose();
    _bounce.dispose();
    super.dispose();
  }

  bool _step(int by) {
    _by = by;
    final done = widget.onStep(by);
    if (!done) {
      _by = 1;
      _refused.value++;
    }
    return done;
  }

  int _from() {
    final by = _by;
    _by = 1;
    return by;
  }

  @override
  Widget build(BuildContext context) {
    final wordy = const {'ru', 'en', 'ja'}.contains(context.app.text.locale);
    final size = wordy ? 38.0 : 50.0;
    final color = Tones.of(context).on;
    return ShakeOn(
      signal: _refused,
      child: ScaleTransition(
        scale: _scale,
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
              _StepKey(by: -1, onStep: _step),
              SizedBox(
                width: 160,
                child: Center(
                  child: switch (widget.live) {
                    final live? => ValueListenableBuilder(
                      valueListenable: live,
                      builder: (context, placed, _) => _Value(
                        placed == null ? widget.value : widget.read!(placed),
                        size: size,
                        color: color,
                      ),
                    ),
                    null => _Rolling(
                      widget.value,
                      size: size,
                      color: color,
                      from: _from,
                      delay: widget.delay,
                      onRoll: () => _bounce.forward(from: 0),
                    ),
                  },
                ),
              ),
              _StepKey(by: 1, onStep: _step),
            ],
          ),
        ),
      ),
    );
  }
}

class _StepKey extends StatefulWidget {
  const _StepKey({required this.by, required this.onStep});

  final int by;
  final bool Function(int by) onStep;

  @override
  State<_StepKey> createState() => _StepKeyState();
}

class _StepKeyState extends State<_StepKey>
    with SingleTickerProviderStateMixin {
  late final _nudge = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 350),
  );
  double get _shift {
    final at = Curve$.back.transform(_nudge.value);
    final share = at < .2 ? at / .2 : math.min(1, (1 - at) / .6);
    return 9 * widget.by * share.toDouble();
  }

  @override
  void dispose() {
    _nudge.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => Enter(
    kind: EnterKind.key,
    child: Slab(
      kind: keyKind(context, depth: 8),
      width: 88,
      height: 56,
      onTap: () {
        if (widget.onStep(widget.by)) {
          _nudge.forward(from: 0);
        }
      },
      child: Center(
        child: AnimatedBuilder(
          animation: _nudge,
          child: Glyph(widget.by < 0 ? Icons$.minus : Icons$.plus, size: 32),
          builder: (context, child) =>
              Transform.translate(offset: Offset(_shift, 0), child: child),
        ),
      ),
    ),
  );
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
