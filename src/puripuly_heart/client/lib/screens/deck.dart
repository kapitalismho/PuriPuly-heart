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

String shortLanguage(Catalog text, String code) => code == 'auto'
    ? text('dashboard.peer_source.automatic')
    : splitNote(text.language(code)).$1;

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
  Timer? _return;
  Roll _roll = const Roll(0, Offset.zero);
  List<List<String>>? _shown;
  DateTime _expected = DateTime(0);

  late final AppModel _app = context.app;
  PresetsState? get _presets => _app.core.presets.value;
  int get _at => _visiting ?? _presets?.activeSlot ?? 1;

  @override
  void initState() {
    super.initState();
    _app.refusedPreset.addListener(_refused);
    _app.reverted.addListener(_reverted);
  }

  @override
  void dispose() {
    _app.refusedPreset.removeListener(_refused);
    _app.reverted.removeListener(_reverted);
    _return?.cancel();
    _settle.dispose();
    super.dispose();
  }

  void _refused() {
    if (_app.refusedPreset.value != null) {
      _shake.value++;
    }
  }

  void _reverted() =>
      _turn(Offset(0, _app.reverted.value!.direction.toDouble()));

  void _turn(Offset direction, {double far = 1}) {
    _expect();
    _roll = Roll(_roll.serial + 1, direction, far: far);
  }

  void _expect() =>
      _expected = DateTime.now().add(const Duration(milliseconds: 1500));

  void _go(int step, Offset direction) {
    final to = (_at - 1 + step) % 3 + 1;
    final slot = _app.slot(to);
    if (slot == null) {
      return;
    }
    if (slot.state == PresetSlotState.unavailable) {
      _shake.value++;
      setState(() => _visiting = null);
      final reason = slot.reasons.firstOrNull;
      reason == null ? _app.say('presets.error.default') : _app.tell(reason);
      return;
    }
    _turn(direction);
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
    return number == (_presets?.activeSlot ?? number) || slot?.values == null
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
        [for (final code in cell) shortLanguage(text, code)],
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
    final under = (at - 1 + (step < 0 ? 1 : 2)) % 3 + 1;
    final underSlot = app.slot(under);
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
                    children: underSlot?.values == null
                        ? [
                            FitText(
                              '+',
                              size: 34,
                              height: 1.35,
                              color: tones.onContainer,
                            ),
                          ]
                        : [
                            for (final line in _pairsAt(under).lines(text))
                              FitText(
                                line,
                                size: 34,
                                height: 1.35,
                                color: tones.onContainer,
                              ),
                            const SizedBox(height: 8),
                            FitText(
                              presetName(text, underSlot!),
                              size: 18,
                              color: tones.onContainer,
                              opacity: .8,
                            ),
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
                                : LanguageCard(
                                    cells: cells,
                                    roll: _roll,
                                    canAdd: [
                                      app.core
                                              .rule(
                                                'languages.secondary_source',
                                              )
                                              ?.applies ??
                                          false,
                                      true,
                                      false,
                                      false,
                                    ],
                                    onLanguage: (cell, index) => app.nav.open(
                                      LanguageCover(
                                        languageFields[cell][index],
                                      ),
                                    ),
                                    onSwap: _swap,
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
    _expect();
    _roll = Roll(_roll.serial + 1, Offset.zero, swapped: row);
    unawaited(
      _app.recorded(
        () => _app.core.run(
          LanguagesSwapCommand(
            channel: row == 0
                ? LanguagesSwapCommandChannel.self
                : LanguagesSwapCommandChannel.peer,
          ),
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
      duration: Time.hover,
      curve: Curve$.out,
      offset: Offset(0, shown ? (second ? 13 / 306 : 7 / 320) : 0),
      child: AnimatedOpacity(
        duration: Time.hover,
        opacity: shown ? (second ? .9 : 1) : 0,
        child: Pressable(
          focusable: false,
          onTap: () => _go(second ? -1 : 1, Offset(0, second ? 1 : -1)),
          builder: (context, hover, down) => DecoratedBox(
            decoration: BoxDecoration(
              color: second
                  ? mix(tones.container, .55, tones.bg)
                  : (hover ? tones.skin : tones.container),
              borderRadius: BorderRadius.circular(panelRadius),
            ),
          ),
        ),
      ),
    ),
  );
}

class _DeckDrag extends PanGestureRecognizer {
  _DeckDrag({super.debugOwner});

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
          scale: hover ? 1.08 : 1,
          child: InkFade(
            color: hover ? tones.primary : tones.skin,
            child: const FitText('+', size: 120),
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
  const Roll(this.serial, this.direction, {this.far = 1, this.swapped});

  final int serial;
  final Offset direction;
  final double far;
  final int? swapped;
}

typedef CardShape = ({
  EdgeInsets inset,
  double text,
  double icon,
  double iconColumn,
  double middle,
  double gap,
  double arrow,
});

const deckShape = (
  inset: EdgeInsets.symmetric(horizontal: 24, vertical: 12),
  text: 40.0,
  icon: 34.0,
  iconColumn: 36.0,
  middle: 56.0,
  gap: 10.0,
  arrow: 46.0,
);

class LanguageCard extends StatelessWidget {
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
  final List<bool> canAdd;
  final void Function(int cell, int index) onLanguage;
  final void Function(int row) onSwap;

  @override
  Widget build(BuildContext context) => Padding(
    padding: deckShape.inset,
    child: LayoutBuilder(
      builder: (context, box) {
        final width =
            (box.maxWidth -
                deckShape.iconColumn -
                deckShape.middle -
                deckShape.gap * 3) /
            2;
        final size = sharedSize(context, cells, deckShape.text, width);
        return Column(
          children: [
            for (var row = 0; row < 2; row++)
              Expanded(
                child: Row(
                  children: [
                    SizedBox(
                      width: deckShape.iconColumn,
                      child: Glyph(
                        row == 0 ? Icons$.mic : Icons$.headset,
                        size: deckShape.icon,
                        color: Tones.of(context).label,
                      ),
                    ),
                    SizedBox(width: deckShape.gap),
                    _cell(row * 2, size),
                    SizedBox(width: deckShape.gap),
                    SwapKey(
                      width: deckShape.middle,
                      size: deckShape.arrow,
                      onTap: () => onSwap(row),
                    ),
                    SizedBox(width: deckShape.gap),
                    _cell(row * 2 + 1, size),
                  ],
                ),
              ),
          ],
        );
      },
    ),
  );

  Widget _cell(int index, double size) => Expanded(
    child: LanguageCell(
      words: cells[index],
      size: size,
      roll: roll,
      order: index,
      row: index ~/ 2,
      side: index % 2,
      canAdd: canAdd[index],
      onTap: (word) => onLanguage(index, word),
    ),
  );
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
    this.ink,
  });

  final double width;
  final double size;
  final VoidCallback? onTap;
  final Color? ink;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    return SizedBox(
      width: width,
      child: Pressable(
        onTap: onTap,
        radius: 12,
        label: context.app.text('dashboard.swap_languages'),
        builder: (context, hover, down) => Center(
          child: AnimatedOpacity(
            duration: const Duration(milliseconds: 150),
            opacity: hover ? 1 : (ink == null ? .6 : .5),
            child: InkFade(
              color: hover ? tones.primary : ink ?? tones.label,
              child: DrawnIcon(Drawn.arrow, size: size),
            ),
          ),
        ),
      ),
    );
  }
}

class LanguageCell extends StatefulWidget {
  const LanguageCell({
    super.key,
    required this.words,
    required this.size,
    required this.roll,
    required this.order,
    required this.row,
    required this.side,
    required this.canAdd,
    required this.onTap,
    this.align = CrossAxisAlignment.center,
  });

  final List<String> words;
  final double size;
  final Roll roll;
  final int order;
  final int row;
  final int side;
  final bool canAdd;
  final void Function(int index)? onTap;
  final CrossAxisAlignment align;

  @override
  State<LanguageCell> createState() => _LanguageCellState();
}

class _LanguageCellState extends State<LanguageCell>
    with SingleTickerProviderStateMixin {
  late final _motion = AnimationController(vsync: this, value: 1);
  List<String>? _old;
  Offset _way = Offset.zero;
  Offset _shift = Offset.zero;
  double _delay = 0;
  bool _hover = false;

  @override
  void didUpdateWidget(LanguageCell old) {
    super.didUpdateWidget(old);
    if (old.words.join('\n') == widget.words.join('\n')) {
      return;
    }
    final roll = widget.roll;
    final swapped = roll.swapped == widget.row;
    _way = swapped ? Offset.zero : roll.direction;
    _shift = swapped ? Offset(widget.side == 0 ? 12 : -12, 0) : Offset.zero;
    _old = _way == Offset.zero ? null : old.words;
    _delay = _way == Offset.zero ? 0 : widget.order * 30;
    _motion
      ..duration = Duration(
        milliseconds: (_delay + (_way == Offset.zero ? 200 : 260)).round(),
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
  Widget build(BuildContext context) => MouseRegion(
    onEnter: (_) => setState(() => _hover = true),
    onExit: (_) => setState(() => _hover = false),
    child: ClipRect(
      child: LayoutBuilder(
        builder: (context, box) => AnimatedBuilder(
          animation: _motion,
          child: _words(widget.words, live: true),
          builder: (context, child) {
            if (!_motion.isAnimating) {
              return child!;
            }
            final way = Offset(
              _way.dx * box.maxWidth * .7 * widget.roll.far,
              _way.dy * box.maxHeight * widget.roll.far,
            );
            final rolls = _way != Offset.zero;
            final entering = Curve$.cubic.transform(
              _part(_delay + (rolls ? 60 : 0), 200),
            );
            final leaving = Curve$.out.transform(_part(_delay, 150));
            return Stack(
              fit: StackFit.expand,
              children: [
                if (_old case final old? when leaving < 1)
                  Opacity(
                    opacity: 1 - leaving,
                    child: Transform.translate(
                      offset: way * leaving,
                      child: _words(old, live: false),
                    ),
                  ),
                Opacity(
                  opacity: entering,
                  child: Transform.translate(
                    offset: (rolls ? -way : _shift) * (1 - entering),
                    child: child,
                  ),
                ),
              ],
            );
          },
        ),
      ),
    ),
  );

  Widget _words(List<String> words, {required bool live}) {
    final alone = words.length < 2;
    final list = Column(
      mainAxisAlignment: MainAxisAlignment.center,
      crossAxisAlignment: widget.align,
      children: [
        for (final (index, word) in words.indexed) ...[
          if (index > 0) const SizedBox(height: 4),
          _word(word, index, live: live),
        ],
      ],
    );
    if (!live || !widget.canAdd || !alone) {
      return SizedBox.expand(child: list);
    }
    return Stack(
      fit: StackFit.expand,
      children: [
        list,
        Padding(
          padding: EdgeInsets.only(top: widget.size * 1.68 + 2),
          child: Align(
            alignment: switch (widget.align) {
              CrossAxisAlignment.start => Alignment.centerLeft,
              CrossAxisAlignment.end => Alignment.centerRight,
              _ => Alignment.center,
            },
            child: _add(),
          ),
        ),
      ],
    );
  }

  Widget _add() => AnimatedOpacity(
    duration: const Duration(milliseconds: 150),
    opacity: _hover ? 1 : 0,
    child: AnimatedScale(
      duration: const Duration(milliseconds: 200),
      curve: Curve$.back,
      scale: _hover ? 1 : .84,
      child: _Word(
        '+',
        size: widget.size * .56,
        rest: Tones.of(context).label,
        height: 1,
        onTap: widget.onTap == null ? null : () => widget.onTap!(1),
      ),
    ),
  );

  Widget _word(String word, int index, {required bool live}) => _Word(
    word,
    size: widget.size,
    height: 1.12,
    onTap: live && widget.onTap != null ? () => widget.onTap!(index) : null,
  );
}

class _Word extends StatelessWidget {
  const _Word(
    this.word, {
    required this.size,
    required this.height,
    required this.onTap,
    this.rest,
  });

  final String word;
  final double size;
  final double height;
  final VoidCallback? onTap;
  final Color? rest;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    final ink = rest ?? Ink.of(context);
    return Pressable(
      onTap: onTap,
      radius: 8,
      builder: (context, hover, down) => AnimatedScale(
        duration: const Duration(milliseconds: 100),
        scale: down ? .96 : 1,
        child: InkFade(
          color: hover && onTap != null ? tones.primary : ink,
          child: FitText(
            word,
            size: size,
            height: height,
            align: TextAlign.center,
          ),
        ),
      ),
    );
  }
}
