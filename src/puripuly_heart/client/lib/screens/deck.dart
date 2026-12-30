import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/gestures.dart';
import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../app/stage.dart';
import '../core/catalog.dart';
import '../core/protocol.dart';
import '../covers/language_cover.dart';
import '../covers/preset_cover.dart';
import '../ui/fit_text.dart';
import '../ui/fonts.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/press.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';

String languageName(Catalog text, String code) => code == 'auto'
    ? text('dashboard.peer_source.automatic')
    : text.language(code);

String shortLanguage(Catalog text, String code) =>
    code == 'auto' ? text('dashboard.peer_source.auto') : text.language(code);

final class Pairs {
  const Pairs(this.own, this.ownTo, this.peer, this.peerTo);

  factory Pairs.of(Object? Function(String key) read) {
    String at(String key) => read('languages.$key') as String? ?? '';
    List<String> both(String first, String second) => [
      at(first),
      if (at(second).isNotEmpty) at(second),
    ];
    return Pairs(
      both('source', 'secondary_source'),
      both('target', 'secondary_target'),
      [at('peer_source')],
      [at('peer_target')],
    );
  }

  final List<String> own;
  final List<String> ownTo;
  final List<String> peer;
  final List<String> peerTo;

  List<List<String>> get cells => [own, ownTo, peer, peerTo];

  List<String> lines(Catalog text) {
    String join(List<String> codes) =>
        codes.map((code) => shortLanguage(text, code)).join(' ');
    return ['${join(own)} → ${join(ownTo)}', '${join(peer)} → ${join(peerTo)}'];
  }
}

const languageFields = [
  ['languages.source', 'languages.secondary_source'],
  ['languages.target', 'languages.secondary_target'],
  ['languages.peer_source'],
  ['languages.peer_target'],
];

double _soft(double value, double limit) {
  final way = value.abs() * .68;
  final knee = limit * .6;
  final shift = way <= knee
      ? way
      : knee + (limit - knee) * (1 - math.exp(-(way - knee) / (limit - knee)));
  return value.sign * shift;
}

class Deck extends StatefulWidget {
  const Deck({super.key});

  @override
  State<Deck> createState() => _DeckState();
}

class _DeckState extends State<Deck> with TickerProviderStateMixin {
  static const _slop = 16.0;

  late final _settle = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 210),
    value: 1,
  );
  final _shake = ValueNotifier(0);
  bool _hover = false;
  bool _dragging = false;
  Offset _pull = Offset.zero;
  int? _visiting;
  int _under = 2;
  Timer? _return;
  Roll _roll = const Roll(0, Offset.zero);
  List<List<String>>? _shown;
  DateTime _expected = DateTime(0);

  late final AppModel _app = context.app;
  PresetsState? get _presets => _app.core.presets.value;
  int get _home => _presets?.activeSlot ?? 1;
  int get _at => _visiting ?? _app.nextPreset.value ?? _home;

  @override
  void initState() {
    super.initState();
    _app.refusedPreset.addListener(_refused);
    _app.reverted.addListener(_reverted);
    _app.swapping.addListener(_swapped);
    _app.nav.addListener(_uncovered);
  }

  @override
  void dispose() {
    _app.refusedPreset.removeListener(_refused);
    _app.reverted.removeListener(_reverted);
    _app.swapping.removeListener(_swapped);
    _app.nav.removeListener(_uncovered);
    _return?.cancel();
    _settle.dispose();
    super.dispose();
  }

  void _refused() {
    if (_app.refusedPreset.value != null) {
      _shake.value++;
    }
  }

  void _uncovered() {
    if (_app.nav.covers.isEmpty && !_hover) {
      _leave();
    }
  }

  void _swapped() {
    _expect();
    _roll = Roll(_roll.serial + 1, Offset.zero, swapped: 0);
  }

  void _reverted() =>
      _turn(Offset(0, _app.reverted.value!.direction.toDouble()));

  void _turn(Offset direction, {bool whole = false}) {
    _expect();
    final serial = _roll.serial + 1;
    _roll = Roll(serial, direction, whole: whole ? serial : 0);
  }

  void _expect() =>
      _expected = DateTime.now().add(const Duration(milliseconds: 1500));

  void _go(int step, Offset direction) {
    final to = (_at - 1 + step) % 3 + 1;
    final slot = _app.slot(to);
    if (slot == null) {
      return;
    }
    if (to == _home && _app.nextPreset.value == null) {
      _turn(direction);
      setState(() => _visiting = null);
      return;
    }
    if (slot.state == PresetSlotState.unavailable) {
      _shake.value++;
      setState(() => _visiting = null);
      _app.explain(slot);
      return;
    }
    _turn(direction, whole: slot.values != null);
    setState(() => _visiting = to);
    if (slot.values != null) {
      unawaited(_use(to, direction));
    }
  }

  Future<void> _use(int slot, Offset direction) async {
    final done = await _app.applyPreset(slot);
    if (!mounted || _visiting != slot) {
      return;
    }
    if (!done) {
      _shake.value++;
      _turn(-direction);
    }
    setState(() => _visiting = null);
  }

  void _leave() {
    _return?.cancel();
    if (_visiting == null) {
      return;
    }
    _return = Timer(const Duration(milliseconds: 900), () {
      final visiting = _visiting;
      if (mounted &&
          !_hover &&
          !_dragging &&
          visiting != null &&
          _app.slot(visiting)?.values == null &&
          _app.nav.covers.isEmpty) {
        setState(() => _visiting = null);
      }
    });
  }

  void _dragEnd(DragEndDetails details) {
    final across = _pull.dx.abs() / 52 >= _pull.dy.abs() / 44;
    final way = across ? _pull.dx : _pull.dy;
    final speed = across
        ? details.velocity.pixelsPerSecond.dx
        : details.velocity.pixelsPerSecond.dy;
    final go =
        way.abs() >= (across ? 52 : 44) ||
        (way.abs() >= 24 && speed.abs() >= 360 && speed * way > 0);
    setState(() => _dragging = false);
    _settle.forward(from: 0);
    if (go) {
      _go(way < 0 ? 1 : -1, across ? Offset(way.sign, 0) : Offset(0, way.sign));
    }
    if (!_hover) {
      _leave();
    }
  }

  void _dragStop() {
    setState(() => _dragging = false);
    _settle.forward(from: 0);
  }

  Matrix4 _pose() {
    final held = _dragging ? 1.0 : 1 - Curve$.back.transform(_settle.value);
    final x = _soft(_pull.dx, 145) * held;
    final y = _soft(_pull.dy, 108) * held;
    return Matrix4.translationValues(x, y, 0)
      ..rotateZ((x * .016 + y * .014) * math.pi / 180)
      ..scaleByDouble(1 + .015 * held, 1 + .015 * held, 1, 1);
  }

  Pairs _pairsAt(int number) {
    final slot = _app.slot(number);
    return number == _home || slot?.values == null
        ? Pairs.of((key) => _app.core.settings[key])
        : Pairs.of((key) => slot!.values![key]);
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: Listenable.merge([
      _app.core.presets,
      _app.core.settings,
      _app.core.catalog,
      _app.core.choices,
      _app.nextPreset,
    ]),
    builder: (context, _) => _build(context),
  );

  Widget _build(BuildContext context) {
    final app = _app;
    final tones = Tones.of(context);
    final text = app.text;
    final at = _at;
    final empty = _visiting != null && app.slot(at)?.values == null;
    final pairs = _pairsAt(at);
    final cells = [
      for (final cell in pairs.cells)
        [for (final code in cell) languageName(text, code)],
    ];
    final before = _shown;
    if (before != null && !_same(before, cells)) {
      if (DateTime.now().isAfter(_expected)) {
        _roll = Roll(_roll.serial + 1, Offset.zero);
      }
      _expected = DateTime(0);
    }
    _shown = cells;
    final step = _pull.dx.abs() / 52 >= _pull.dy.abs() / 44
        ? _pull.dx
        : _pull.dy;
    if (_dragging) {
      _under = (at - 1 + (step < 0 ? 1 : 2)) % 3 + 1;
    }
    final underSlot = app.slot(_under);
    final far = math.min(
      1.0,
      math.max(_pull.dx.abs() / 52, _pull.dy.abs() / 44),
    );
    final shown = _hover || _dragging;
    return MouseRegion(
      onEnter: (_) {
        _return?.cancel();
        setState(() => _hover = true);
      },
      onExit: (_) {
        setState(() => _hover = false);
        _leave();
      },
      cursor: _dragging ? SystemMouseCursors.grabbing : SystemMouseCursors.grab,
      child: Stack(
        clipBehavior: Clip.none,
        children: [
          _peek(shown: shown, second: true, tones: tones),
          _peek(shown: shown, second: false, tones: tones),
          Positioned.fill(
            bottom: 13,
            child: AnimatedOpacity(
              duration: _dragging ? Duration.zero : Time.hover,
              opacity: _dragging ? far : 0,
              child: DecoratedBox(
                decoration: BoxDecoration(
                  color: tones.container,
                  borderRadius: BorderRadius.circular(panelRadius),
                ),
                child: Padding(
                  padding: const EdgeInsets.symmetric(horizontal: 24),
                  child: Column(
                    mainAxisAlignment: MainAxisAlignment.center,
                    children: _under != _home && underSlot?.values == null
                        ? [
                            FitText(
                              '+',
                              size: 34,
                              height: 1.35,
                              color: tones.onContainer,
                            ),
                          ]
                        : [
                            for (final line in _pairsAt(_under).lines(text))
                              FitText(
                                line,
                                size: 34,
                                height: 1.35,
                                color: tones.onContainer,
                              ),
                            if (underSlot?.values != null) ...[
                              const SizedBox(height: 8),
                              FitText(
                                presetName(text, underSlot!),
                                size: 18,
                                color: tones.onContainer,
                                opacity: .8,
                              ),
                            ],
                          ],
                  ),
                ),
              ),
            ),
          ),
          Positioned.fill(
            bottom: 13,
            child: ShakeOn(
              signal: _shake,
              child: AnimatedBuilder(
                animation: _settle,
                builder: (context, child) => Transform(
                  alignment: Alignment.center,
                  transform: _pose(),
                  child: child,
                ),
                child: RawGestureDetector(
                  gestures: {
                    _DeckDrag: GestureRecognizerFactoryWithHandlers<_DeckDrag>(
                      () => _DeckDrag(debugOwner: this),
                      (drag) => drag
                        ..dragStartBehavior = DragStartBehavior.down
                        ..onStart = (_) {
                          _return?.cancel();
                          setState(() {
                            _dragging = true;
                            _pull = Offset.zero;
                          });
                        }
                        ..onUpdate = (details) {
                          setState(() => _pull += details.delta);
                        }
                        ..onEnd = _dragEnd
                        ..onCancel = () {
                          if (_dragging) {
                            _dragStop();
                          }
                        },
                    ),
                  },
                  behavior: HitTestBehavior.opaque,
                  child: DecoratedBox(
                    decoration: BoxDecoration(
                      color: tones.surface,
                      borderRadius: BorderRadius.circular(panelRadius),
                    ),
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(panelRadius),
                      child: Stack(
                        fit: StackFit.expand,
                        children: [
                          _Flip(
                            empty: empty,
                            from: _roll.direction,
                            child: empty
                                ? _Plus(
                                    onTap: () => app.nav.open(
                                      PresetCover.fresh(app, at),
                                    ),
                                  )
                                : IgnorePointer(
                                    ignoring: _dragging,
                                    child: LanguageCard(
                                      cells: cells,
                                      roll: _roll,
                                      canAdd:
                                          app.core
                                              .rule(
                                                'languages.secondary_source',
                                              )
                                              ?.applies ??
                                          false,
                                      onLanguage: (cell, index) => app.nav.open(
                                        LanguageCover(
                                          languageFields[cell][index],
                                        ),
                                      ),
                                      onSwap: _swap,
                                    ),
                                  ),
                          ),
                          Positioned(
                            top: 11,
                            left: 0,
                            right: 0,
                            child: IgnorePointer(
                              child: AnimatedOpacity(
                                duration: Time.hover,
                                opacity: shown ? 1 : 0,
                                child: AnimatedSlide(
                                  duration: Time.hover,
                                  offset: shown
                                      ? Offset.zero
                                      : const Offset(0, -.4),
                                  child: Center(child: _Grip(tones.skin)),
                                ),
                              ),
                            ),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ],
      ),
    );
  }

  static bool _same(List<List<String>> a, List<List<String>> b) {
    for (final (index, cell) in a.indexed) {
      if (cell.join('\n') != b[index].join('\n')) {
        return false;
      }
    }
    return true;
  }

  void _swap(int row) {
    if (row == 0) {
      unawaited(_app.swapOwnLanguages());
      return;
    }
    _expect();
    _roll = Roll(_roll.serial + 1, Offset.zero, swapped: row);
    unawaited(
      _app.recorded(
        () => _app.core.run(
          const LanguagesSwapCommand(channel: LanguagesSwapCommandChannel.peer),
        ),
      ),
    );
  }

  Widget _peek({
    required bool shown,
    required bool second,
    required Tones tones,
  }) => Positioned(
    top: second ? 32 : 18,
    left: second ? 34 : 16,
    right: second ? 34 : 16,
    bottom: 13,
    child: AnimatedSlide(
      duration: shown ? Time.hover : const Duration(milliseconds: 150),
      curve: Curve$.out,
      offset: Offset(0, shown ? (second ? 13 / 306 : 7 / 320) : 0),
      child: AnimatedOpacity(
        duration: shown ? Time.hover : const Duration(milliseconds: 150),
        opacity: shown ? (second ? .9 : 1) : 0,
        child: Pressable(
          focusable: false,
          onTap: () => _go(second ? -1 : 1, Offset(0, second ? 1 : -1)),
          builder: (context, hover, down) => DecoratedBox(
            decoration: BoxDecoration(
              color: hover
                  ? tones.skin
                  : second
                  ? mix(tones.container, .55, tones.bg)
                  : tones.container,
              borderRadius: BorderRadius.circular(panelRadius),
            ),
          ),
        ),
      ),
    ),
  );
}

class _DeckDrag extends PanGestureRecognizer {
  _DeckDrag({super.debugOwner})
    : super(
        supportedDevices: const {
          PointerDeviceKind.mouse,
          PointerDeviceKind.touch,
          PointerDeviceKind.stylus,
          PointerDeviceKind.invertedStylus,
        },
      );

  @override
  bool hasSufficientGlobalDistanceToAccept(
    PointerDeviceKind pointerDeviceKind,
    double? deviceTouchSlop,
  ) => globalDistanceMoved.abs() > _DeckState._slop;
}

class _Grip extends StatelessWidget {
  const _Grip(this.color);

  final Color color;

  @override
  Widget build(BuildContext context) =>
      CustomPaint(size: const Size(25, 15), painter: _GripPainter(color));
}

class _GripPainter extends CustomPainter {
  const _GripPainter(this.color);

  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint()..color = color;
    for (var index = 0; index < 6; index++) {
      canvas.drawCircle(
        Offset(index % 3 * 10 + 2.5, index ~/ 3 * 10 + 2.5),
        2.5,
        paint,
      );
    }
  }

  @override
  bool shouldRepaint(_GripPainter old) => old.color != color;
}

class _Plus extends StatelessWidget {
  const _Plus({required this.onTap});

  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    return Pressable(
      onTap: onTap,
      radius: panelRadius,
      face: tones.surface,
      label: context.app.text('presets.deck.create'),
      builder: (context, hover, down) => Center(
        child: AnimatedScale(
          duration: Time.hover,
          curve: Curve$.out,
          scale: down ? .97 : (hover ? 1.08 : 1),
          child: InkFade(
            color: hover ? tones.primary : tones.label,
            child: const Glyph(Icons$.plus, size: 62),
          ),
        ),
      ),
    );
  }
}

class _Flip extends StatefulWidget {
  const _Flip({required this.empty, required this.from, required this.child});

  final bool empty;
  final Offset from;
  final Widget child;

  @override
  State<_Flip> createState() => _FlipState();
}

class _FlipState extends State<_Flip> with SingleTickerProviderStateMixin {
  late final _motion = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 200),
    value: 1,
  );

  @override
  void didUpdateWidget(_Flip old) {
    super.didUpdateWidget(old);
    if (old.empty != widget.empty) {
      _motion.forward(from: 0);
    }
  }

  @override
  void dispose() {
    _motion.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => AnimatedBuilder(
    animation: _motion,
    child: widget.child,
    builder: (context, child) {
      final t = Curve$.cubic.transform(_motion.value);
      return Opacity(
        opacity: t,
        child: Transform.translate(
          offset: Offset(
            -widget.from.dx * 48 * (1 - t),
            -widget.from.dy * 40 * (1 - t),
          ),
          child: child,
        ),
      );
    },
  );
}

final class Roll {
  const Roll(this.serial, this.direction, {this.swapped, this.whole = 0});

  final int serial;
  final Offset direction;
  final int? swapped;
  final int whole;
}

const _cardSizes = [40.0, 36.0, 32.0, 28.0, 24.0, 20.0, 16.0];
const _cardGap = 10.0;
const _slotInset = 12.0;
const _slotGap = 2.0;
const _rowGap = 20.0;

class LanguageCard extends StatefulWidget {
  const LanguageCard({
    super.key,
    required this.cells,
    required this.roll,
    required this.canAdd,
    required this.onLanguage,
    required this.onSwap,
  });

  final List<List<String>> cells;
  final Roll roll;
  final bool canAdd;
  final void Function(int cell, int index) onLanguage;
  final void Function(int row) onSwap;

  @override
  State<LanguageCard> createState() => _LanguageCardState();
}

class _LanguageCardState extends State<LanguageCard> {
  final _turns = <(int, int), int>{};
  int _serial = 0;
  bool _covered = false;

  static double _units(String word) => word.runes.fold(
    0,
    (sum, rune) =>
        sum +
        (rune >= 0x3000
            ? 2
            : rune >= 0x400 && rune < 0x530
            ? 1.26
            : 1),
  );

  static double _column(double size) => size - 6;
  static double _middle(double size) => size + 16;

  double _size(double width) {
    final longest = widget.cells
        .expand((cell) => cell)
        .fold(0.0, (most, word) => math.max(most, _units(word)));
    return _cardSizes.firstWhere(
      (size) =>
          longest * size / 2 <=
          (width - _column(size) - _middle(size) - _cardGap * 3) / 2 -
              _slotInset * 2,
      orElse: () => _cardSizes.last,
    );
  }

  static String _at(List<List<String>> cells, int cell, int index) =>
      cells[cell].elementAtOrNull(index) ?? '';

  @override
  void didUpdateWidget(LanguageCard old) {
    super.didUpdateWidget(old);
    final slots = [
      for (var cell = 0; cell < 4; cell++)
        for (var index = 0; index < (cell < 2 ? 2 : 1); index++) (cell, index),
    ];
    var moving = [
      for (final (cell, index) in slots)
        if (_at(old.cells, cell, index) != _at(widget.cells, cell, index))
          (cell, index),
    ];
    if (moving.isEmpty && widget.roll.whole > old.roll.whole) {
      moving = [
        for (final (cell, index) in slots)
          if (_at(widget.cells, cell, index).isNotEmpty) (cell, index),
      ];
    }
    if (moving.isEmpty || old.cells.every((cell) => cell.join().isEmpty)) {
      return;
    }
    _serial++;
    _covered = context.app.nav.covers.isNotEmpty;
    _turns
      ..clear()
      ..addAll({for (final (turn, slot) in moving.indexed) slot: turn});
  }

  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.symmetric(horizontal: 24, vertical: 12),
    child: LayoutBuilder(
      builder: (context, box) {
        final size = _size(box.maxWidth);
        final height = 16 + (size * 1.3).roundToDouble();
        return Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            _row(0, size, height),
            const SizedBox(height: _rowGap),
            _row(1, size, height),
          ],
        );
      },
    ),
  );

  Widget _row(int row, double size, double height) => Row(
    crossAxisAlignment: CrossAxisAlignment.start,
    children: [
      SizedBox(
        width: _column(size),
        height: height,
        child: Align(
          alignment: Alignment.centerLeft,
          child: Glyph(
            row == 0 ? Icons$.mic : Icons$.headset,
            size: _column(size),
            color: Tones.of(context).label,
          ),
        ),
      ),
      const SizedBox(width: _cardGap),
      _cell(row * 2, size, height),
      const SizedBox(width: _cardGap),
      SizedBox(
        height: height,
        child: SwapKey(
          width: _middle(size),
          size: size + 6,
          onTap: () => widget.onSwap(row),
        ),
      ),
      const SizedBox(width: _cardGap),
      _cell(row * 2 + 1, size, height),
    ],
  );

  Widget _cell(int cell, double size, double height) => Expanded(
    child: _SlotPair(
      builder: (shown) => Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          for (var index = 0; index < (cell < 2 ? 2 : 1); index++) ...[
            if (index > 0) const SizedBox(height: _slotGap),
            SizedBox(
              height: height,
              child: _LanguageSlot(
                word: _at(widget.cells, cell, index),
                size: size,
                serial: _turns.containsKey((cell, index)) ? _serial : 0,
                turn: _turns[(cell, index)] ?? 0,
                roll: widget.roll,
                covered: _covered,
                row: cell ~/ 2,
                side: cell % 2,
                offered: shown && index > 0,
                onTap: index > 0 && cell == 0 && !widget.canAdd
                    ? null
                    : () => widget.onLanguage(cell, index),
              ),
            ),
          ],
        ],
      ),
    ),
  );
}

class _SlotPair extends StatefulWidget {
  const _SlotPair({required this.builder});

  final Widget Function(bool hover) builder;

  @override
  State<_SlotPair> createState() => _SlotPairState();
}

class _SlotPairState extends State<_SlotPair> {
  bool _hover = false;

  @override
  Widget build(BuildContext context) => MouseRegion(
    onEnter: (_) => setState(() => _hover = true),
    onExit: (_) => setState(() => _hover = false),
    child: widget.builder(_hover),
  );
}

class _LanguageSlot extends StatefulWidget {
  const _LanguageSlot({
    required this.word,
    required this.size,
    required this.serial,
    required this.turn,
    required this.roll,
    required this.covered,
    required this.row,
    required this.side,
    required this.offered,
    required this.onTap,
  });

  final String word;
  final double size;
  final int serial;
  final int turn;
  final Roll roll;
  final bool covered;
  final int row;
  final int side;
  final bool offered;
  final VoidCallback? onTap;

  @override
  State<_LanguageSlot> createState() => _LanguageSlotState();
}

class _LanguageSlotState extends State<_LanguageSlot>
    with SingleTickerProviderStateMixin {
  static const _leave = 150.0;
  static const _enter = 200.0;
  static const _pop = 230.0;

  late final _motion = AnimationController(vsync: this, value: 1);
  String? _old;
  Offset _way = Offset.zero;
  Offset _shift = Offset.zero;
  bool _added = false;
  double _delay = 0;

  @override
  void didUpdateWidget(_LanguageSlot old) {
    super.didUpdateWidget(old);
    if (widget.serial == 0 || widget.serial == old.serial) {
      return;
    }
    final roll = widget.roll;
    _old = null;
    _way = _shift = Offset.zero;
    _added = false;
    _delay = 0;
    if (roll.swapped == widget.row) {
      _shift = Offset(widget.side == 0 ? 12 : -12, 0);
    } else if (roll.direction != Offset.zero) {
      _way = roll.direction;
      _old = old.word;
      _delay = widget.turn * 30;
    } else if (widget.word.isEmpty) {
      _motion.value = 1;
      return;
    } else {
      _added = old.word.isEmpty;
      _shift = Offset(0, _added ? -7 : -6);
      _delay = widget.covered ? 490 : 60;
    }
    _motion
      ..duration = Duration(
        milliseconds:
            (_delay + (_old == null ? 0 : 60) + (_added ? _pop : _enter))
                .round(),
      )
      ..forward(from: 0);
  }

  @override
  void dispose() {
    _motion.dispose();
    super.dispose();
  }

  double _part(double start, double length) =>
      ((_motion.value * _motion.duration!.inMilliseconds - start) / length)
          .clamp(0, 1);

  @override
  Widget build(BuildContext context) => Pressable(
    onTap: widget.word.isEmpty && !widget.offered ? null : widget.onTap,
    radius: 12,
    builder: (context, hover, down) => AnimatedScale(
      duration: const Duration(milliseconds: 100),
      curve: Curve$.out,
      scale: down ? .96 : 1,
      child: ClipRRect(
        borderRadius: BorderRadius.circular(12),
        child: LayoutBuilder(
          builder: (context, box) => AnimatedBuilder(
            animation: _motion,
            child: widget.word.isEmpty
                ? _add(hover)
                : _word(widget.word, hover: hover),
            builder: (context, child) => _motion.isAnimating
                ? _moving(box.biggest, child!, hover)
                : child!,
          ),
        ),
      ),
    ),
  );

  Widget _moving(Size size, Widget child, bool hover) {
    final way = Offset(_way.dx * size.width * .7, _way.dy * size.height);
    final old = _old;
    final start = _delay + (old == null ? 0 : 60);
    final entering = Curve$.cubic.transform(_part(start, _enter));
    final leaving = Curve$.out.transform(_part(_delay, _leave));
    return Stack(
      fit: StackFit.expand,
      children: [
        if (old != null && old.isNotEmpty && leaving < 1)
          Opacity(
            opacity: 1 - leaving,
            child: Transform.translate(
              offset: way * leaving,
              child: _word(old, hover: false),
            ),
          ),
        Opacity(
          opacity: entering,
          child: Transform.translate(
            offset: (old == null ? _shift : -way) * (1 - entering),
            child: Transform.scale(
              scale: _added
                  ? .9 + .1 * Curve$.back.transform(_part(start, _pop))
                  : 1,
              child: child,
            ),
          ),
        ),
      ],
    );
  }

  Widget _word(String word, {required bool hover}) => Center(
    child: InkFade(
      color: hover ? Tones.of(context).primary : Ink.of(context),
      child: FitText(
        word,
        size: widget.size,
        height: 1.12,
        align: TextAlign.center,
      ),
    ),
  );

  Widget _add(bool hover) {
    final tones = Tones.of(context);
    return AnimatedOpacity(
      duration: const Duration(milliseconds: 150),
      curve: Curve$.out,
      opacity: widget.offered ? 1 : 0,
      child: AnimatedScale(
        duration: const Duration(milliseconds: 200),
        curve: Curve$.back,
        scale: widget.offered ? 1 : .84,
        child: Center(
          child: InkFade(
            color: widget.onTap == null
                ? Ink.of(context).withValues(alpha: .35)
                : hover
                ? tones.primary
                : tones.label,
            child: Glyph(Icons$.add, size: widget.size - 6),
          ),
        ),
      ),
    );
  }
}

double sharedSize(
  BuildContext context,
  List<List<String>> cells,
  double from,
  double width,
) {
  final style = DefaultTextStyle.of(context).style.copyWith(height: 1.12);
  var size = from;
  for (final word in cells.expand((cell) => cell)) {
    size = fittedSize(
      (size) => TextSpan(
        text: keepWords(word),
        style: style.copyWith(fontSize: size),
      ),
      from: size,
      maxWidth: width,
      lines: 1,
    );
  }
  return size;
}

class SwapKey extends StatelessWidget {
  const SwapKey({
    super.key,
    required this.width,
    required this.size,
    required this.onTap,
    this.down = false,
  });

  final double width;
  final double size;
  final VoidCallback? onTap;
  final bool down;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    return SizedBox(
      width: width,
      child: Pressable(
        onTap: onTap,
        radius: 12,
        label: context.app.text('dashboard.swap_languages'),
        builder: (context, hover, _) => OverflowBox(
          alignment: Alignment.centerLeft,
          maxWidth: math.max(width, size),
          child: Center(
            child: AnimatedOpacity(
              duration: const Duration(milliseconds: 150),
              opacity: hover ? 1 : .6,
              child: InkFade(
                color: hover ? tones.primary : tones.label,
                child: RotatedBox(
                  quarterTurns: down ? 1 : 0,
                  child: DrawnIcon(Drawn.arrow, size: size),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}
