import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/gestures.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../app/covers.dart';
import '../app/nav.dart';
import '../app/passage.dart';
import '../app/shell.dart';
import '../core/language_order.dart';
import '../screens/deck.dart';
import '../ui/covered.dart';
import '../ui/fit_text.dart';
import '../ui/fonts.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/press.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'film.dart';
import 'question.dart';
import 'timeline.dart';

enum _Phase { waiting, playing, asking }

class FirstRun extends StatefulWidget {
  const FirstRun({super.key, required this.dashboard, required this.returning});

  final GlobalKey dashboard;
  final bool returning;

  @override
  State<FirstRun> createState() => _FirstRunState();
}

class _FirstRunState extends State<FirstRun> with TickerProviderStateMixin {
  static const _skipRate = 9.0;
  static const _longestStep = 50.0;

  late final AppModel _app = context.app;
  late final _passage = Passage.of(context);
  late final _ticker = createTicker(_tick);
  late final _sway = EndlessMotion(
    vsync: this,
    duration: const Duration(milliseconds: 9000),
  );
  final _focus = FocusScopeNode(debugLabel: 'first run');
  final _frame = ValueNotifier(0);
  String? _mine;
  String? _first;
  Film? _film;
  Ending? _ending;
  _Phase _phase = _Phase.waiting;
  Duration _last = Duration.zero;
  double _time = 0;
  double? _skip;
  bool _touched = false;
  bool _leaving = false;
  double _rolled = 0;
  Color? _title;
  _Grid? _grid;

  Film get film => _film!;
  String get _own => _mine ?? _app.text.locale;
  bool get _scrolls =>
      _phase == _Phase.waiting && _app.nav.place == Place.about;
  bool get _passing => _scrolls && _passage.shown.value < 1;

  @override
  void initState() {
    super.initState();
    _passage.sway = 0;
    _sway.addListener(_swayed);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted && !_leaving) {
        _enter();
      }
    });
    _app.core.catalog.addListener(_localeChanged);
    if (widget.returning) {
      _answer();
      _app.core.settings.addListener(_settingsChanged);
    }
  }

  TickerFuture _show(double to) => _scrolls
      ? _passage.scroll(to)
      : _passage.shown.animateTo(
          to,
          duration: const Duration(milliseconds: 200),
        );

  Future<void> _enter() async {
    await _show(1);
    if (mounted && !_leaving && _phase == _Phase.waiting) {
      _sway.play();
    }
  }

  bool _answer() {
    final settings = _app.core.settings;
    final own = settings.text('languages.source');
    final target = settings.text('languages.target');
    final known = own.isNotEmpty && target.isNotEmpty;
    final mine = known ? own : _own;
    final first = known ? target : suggestions(mine).first;
    if (mine == _mine && first == _first || _ending?.dashboard != null) {
      return false;
    }
    _mine = mine;
    _first = first;
    _ending = Ending(code: first, key: 0);
    return true;
  }

  void _settingsChanged() {
    if (_answer()) {
      setState(_make);
    }
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    _ending?.forget();
    _make();
  }

  @override
  void dispose() {
    _app.core.catalog.removeListener(_localeChanged);
    _app.core.settings.removeListener(_settingsChanged);
    _ticker.dispose();
    _sway.dispose();
    _focus.dispose();
    _frame.dispose();
    _ending?.forget();
    super.dispose();
  }

  void _localeChanged() => setState(_make);

  void _make() {
    final sway = _film?.sway ?? 0;
    _film =
        Film(
            text: _app.text,
            tones: Tones.of(context),
            question: Question(
              _app.text,
              own: _own,
              codes: suggestions(_own, _first),
            ),
            pressed: _touched,
            ending: _ending,
          )
          ..sway = sway
          ..waiting = _phase == _Phase.waiting;
    if (_phase == _Phase.asking) {
      _time = film.asked;
    }
    _title = film.titleAt(_time);
  }

  void _resume() {
    _last = Duration.zero;
    _ticker.start();
  }

  void _swayed() {
    final half = _sway.value * 2;
    _passage.sway = film.sway = half < 1
        ? Ease.soft.transform(half)
        : 1 - Ease.soft.transform(half - 1);
    _frame.value++;
  }

  void _tick(Duration elapsed) {
    final passed = math.min(
      (elapsed - _last).inMicroseconds / 1000,
      _longestStep,
    );
    _last = elapsed;
    _play(passed);
  }

  void _play(double passed) {
    final skip = _skip;
    _time += passed * (skip == null ? 1 : _skipRate);
    if (skip != null && _time >= skip) {
      _time = skip;
      _skip = null;
    }
    if (_ending == null && _time >= film.asked) {
      _ticker.stop();
      setState(() {
        _time = film.asked;
        _phase = _Phase.asking;
        _title = film.titleAt(_time);
      });
      return;
    }
    if (_ending case final ending?) {
      if (ending.dashboard == null && _time >= film.revealed) {
        _takeDashboard(ending);
      }
      if (_time >= film.length) {
        _ticker.stop();
        unawaited(_finish());
        return;
      }
    }
    final title = film.titleAt(_time);
    if (title != _title) {
      setState(() => _title = title);
    }
    _frame.value++;
  }

  Future<void> _finish() async {
    await _show(0);
    _app.closeIntro();
  }

  void _leave() {
    if (widget.returning && !_leaving) {
      _leaving = true;
      _sway.rest();
      _ticker.stop();
      unawaited(_finish());
    }
  }

  void _roll(double delta) {
    if (!_scrolls) {
      return;
    }
    final rolled = _rolled + delta;
    _rolled = _leaving ? math.max(0, rolled) : math.min(0, rolled);
    if (_rolled.abs() < 60) {
      return;
    }
    _rolled = 0;
    if (_leaving) {
      _leaving = false;
      unawaited(_enter());
    } else {
      _leave();
    }
  }

  void _begin() {
    if (_leaving) {
      return;
    }
    _passage.shown.value = 1;
    if (_app.nav.place != Place.dash) {
      _app.nav.go(Place.dash, arrival: Arrival.still);
    }
    _sway.rest();
    setState(() {
      _phase = _Phase.playing;
      _make();
    });
    _resume();
  }

  void _next() {
    if (_phase != _Phase.playing || _skip != null) {
      return;
    }
    final stop = film.stops
        .where((stop) => stop > _time + 120)
        .fold(film.length, math.min);
    _skip = math.min(stop, film.length - 20);
  }

  void _again() {
    setState(() {
      _grid = null;
      _time = film.stops.first;
      _phase = _Phase.playing;
    });
    _resume();
  }

  void _setOwn(String code) => setState(() {
    _mine = code;
    if (_first == code) {
      _first = null;
    }
    _grid = null;
    _make();
  });

  void _choose(String code) {
    if (!film.question.codes.contains(code)) {
      _first = code;
    }
    unawaited(
      _app.settleFirstRun({
        'languages.source': _own,
        'languages.target': code,
        'languages.peer_source': code,
        'languages.peer_target': _own,
      }),
    );
    setState(() {
      _ending = Ending(
        code: code,
        key: suggestions(_own, _first).indexOf(code),
      );
      _grid = null;
      _phase = _Phase.playing;
      _make();
      _time = film.asked;
    });
    _resume();
  }

  void _takeDashboard(Ending ending) {
    final boundary =
        widget.dashboard.currentContext!.findRenderObject()!
            as RenderRepaintBoundary;
    ending.scale = View.of(context).physicalSize.width / designWidth;
    ending.dashboard = boundary.toImageSync(pixelRatio: ending.scale);
  }

  void _press(PointerDownEvent event) {
    _touched = true;
    if (event.buttons & kBackMouseButton != 0) {
      _closeGrid();
      _leave();
    }
  }

  void _closeGrid() {
    if (_grid != null) {
      setState(() => _grid = null);
    }
  }

  KeyEventResult _key(FocusNode node, KeyEvent event) {
    if (event is KeyUpEvent) {
      return KeyEventResult.ignored;
    }
    final key = event.logicalKey;
    final back =
        key == LogicalKeyboardKey.escape ||
        key == LogicalKeyboardKey.arrowLeft &&
            HardwareKeyboard.instance.isAltPressed;
    if (_phase == _Phase.asking && !back) {
      final way = switch (key) {
        LogicalKeyboardKey.arrowLeft => const Offset(-1, 0),
        LogicalKeyboardKey.arrowRight => const Offset(1, 0),
        LogicalKeyboardKey.arrowUp => const Offset(0, -1),
        LogicalKeyboardKey.arrowDown => const Offset(0, 1),
        _ => null,
      };
      if (way != null) {
        aim(_focus, way.dx, way.dy);
        return KeyEventResult.handled;
      }
    }
    if (event is KeyRepeatEvent) {
      return KeyEventResult.ignored;
    }
    _touched = false;
    final go =
        key == LogicalKeyboardKey.enter ||
        key == LogicalKeyboardKey.numpadEnter ||
        key == LogicalKeyboardKey.space;
    switch (_phase) {
      case _Phase.waiting when go:
        _begin();
      case _Phase.playing when go:
        _next();
      case _Phase.asking when back:
        _closeGrid();
      case _ when back && widget.returning:
        _leave();
      case _Phase.waiting when key == LogicalKeyboardKey.pageUp:
        _roll(-60);
      case _Phase.waiting when key == LogicalKeyboardKey.pageDown:
        _roll(60);
      default:
        return KeyEventResult.ignored;
    }
    return KeyEventResult.handled;
  }

  @override
  Widget build(BuildContext context) => AnimatedBuilder(
    animation: _passage.shown,
    builder: (context, child) =>
        Opacity(opacity: _scrolls ? 1 : _passage.shown.value, child: child),
    child: Listener(
      behavior: HitTestBehavior.opaque,
      onPointerDown: _press,
      onPointerSignal: (event) {
        if (event is PointerScrollEvent) {
          _roll(event.scrollDelta.dy * View.of(context).devicePixelRatio);
        }
      },
      onPointerPanZoomUpdate: (event) => _roll(-event.panDelta.dy * 2),
      child: FocusScope(
        node: _focus,
        autofocus: true,
        onKeyEvent: _key,
        child: BlockSemantics(
          child: Stack(
            fit: StackFit.expand,
            children: [
              if (_phase == _Phase.asking)
                ColoredBox(color: Tones.of(context).bg)
              else
                AnimatedBuilder(
                  animation: _passage.shown,
                  builder: (context, child) =>
                      Opacity(opacity: _passing ? 0 : 1, child: child),
                  child: GestureDetector(
                    behavior: HitTestBehavior.opaque,
                    onTap: _next,
                    child: RepaintBoundary(
                      child: CustomPaint(
                        painter: _FilmPainter(film, () => _time, _frame),
                      ),
                    ),
                  ),
                ),
              if (_phase == _Phase.waiting) _start(context),
              if (_phase == _Phase.asking)
                ExcludeFocus(
                  excluding: _grid != null,
                  child: _QuestionKeys(
                    question: film.question,
                    covered: _grid != null,
                    onOwn: () => setState(() => _grid = _Grid.own),
                    onMore: () => setState(() => _grid = _Grid.other),
                    onChoose: _choose,
                  ),
                ),
              if (_grid case final grid?)
                _LanguageGrid(
                  key: ValueKey(grid),
                  grid: grid,
                  own: _own,
                  onChosen: grid == _Grid.own ? _setOwn : _choose,
                  onClose: _closeGrid,
                ),
              const Positioned(
                left: 0,
                right: 0,
                top: 0,
                height: titleKeySize,
                child: DragArea(),
              ),
              Positioned(
                right: 0,
                top: 0,
                child: TitleKeys(
                  ink: _title,
                  leading: IgnorePointer(
                    ignoring: _phase != _Phase.asking,
                    child: AnimatedOpacity(
                      duration: const Duration(milliseconds: 200),
                      opacity: _phase == _Phase.asking ? 1 : 0,
                      child: TitleKey(
                        Icons$.replay,
                        hoverInk: Tones.of(context).primary,
                        label: _app.text('first_run.again'),
                        onTap: _again,
                      ),
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    ),
  );

  Widget _start(BuildContext context) {
    final tones = Tones.of(context);
    final label = _app.text('first_run.start');
    return Positioned.fromRect(
      rect: Film.startKey,
      child: AnimatedBuilder(
        animation: _passage.shown,
        builder: (context, child) => Transform.translate(
          offset: Offset(
            0,
            _passing ? 150 * (1 - _passage.part(270, 340, Curve$.back)) : 0,
          ),
          child: child,
        ),
        child: Slab(
          kind: SlabKind(
            depth: 16,
            radius: 26,
            face: tones.face,
            edge: tones.activeEdge,
            ink: tones.primary,
          ),
          label: label,
          onTap: _begin,
          child: Center(
            child: _Lettering(label, size: Film.startSize(_app.text)),
          ),
        ),
      ),
    );
  }
}

class _FilmPainter extends CustomPainter {
  _FilmPainter(this.film, this.time, Listenable frame) : super(repaint: frame);

  final Film film;
  final double Function() time;

  @override
  void paint(Canvas canvas, Size size) => film.paint(canvas, time());

  @override
  bool shouldRepaint(_FilmPainter old) => old.film != film;
}

class _Lettering extends StatelessWidget {
  const _Lettering(this.text, {required this.size});

  final String text;
  final double size;

  @override
  Widget build(BuildContext context) {
    final style = uiTextStyle(
      context.app.text.locale,
      Ink.of(context),
    ).copyWith(fontSize: size, height: 1.2);
    return Text(
      text,
      style: style,
      strutStyle: StrutStyle.fromTextStyle(style, forceStrutHeight: true),
      softWrap: false,
      maxLines: 1,
      overflow: TextOverflow.visible,
    );
  }
}

class _QuestionKeys extends StatefulWidget {
  const _QuestionKeys({
    required this.question,
    required this.covered,
    required this.onOwn,
    required this.onMore,
    required this.onChoose,
  });

  final Question question;
  final bool covered;
  final VoidCallback onOwn;
  final VoidCallback onMore;
  final ValueChanged<String> onChoose;

  @override
  State<_QuestionKeys> createState() => _QuestionKeysState();
}

class _QuestionKeysState extends State<_QuestionKeys>
    with SingleTickerProviderStateMixin {
  static const _round = 2600;
  static const _between = 160;
  static const _hopping = _round * 24 ~/ 100 + 3 * _between;

  late final _nudge =
      AnimationController(
        vsync: this,
        duration: const Duration(milliseconds: _hopping),
      )..addStatusListener((status) {
        if (status == AnimationStatus.completed) {
          _rest(_round - _hopping);
        }
      });
  Timer? _pause;
  String? _over;
  bool _calm = false;

  @override
  void initState() {
    super.initState();
    covered.addListener(_settle);
    _settle();
  }

  @override
  void didUpdateWidget(_QuestionKeys old) {
    super.didUpdateWidget(old);
    if (widget.covered != old.covered) {
      _settle();
    }
  }

  @override
  void dispose() {
    covered.removeListener(_settle);
    _pause?.cancel();
    _nudge.dispose();
    super.dispose();
  }

  void _rest(int milliseconds) => _pause = Timer(
    Duration(milliseconds: milliseconds),
    () => _nudge.forward(from: 0),
  );

  void _settle() {
    _pause?.cancel();
    _nudge.value = 0;
    if (!_calm && !widget.covered && !covered.value) {
      _rest(500);
    }
  }

  double _lift(int index) {
    final share = (_nudge.value * _hopping - index * _between) / _round;
    double move(double from, double to, double start, double stop) =>
        from +
        (to - from) * Ease.soft.transform((share - start) / (stop - start));
    return switch (share) {
      <= 0 => 0,
      < .09 => move(0, -9, 0, .09),
      < .17 => move(-9, 2, .09, .17),
      < .24 => move(2, 0, .17, .24),
      _ => 0,
    };
  }

  void _hover(String? code, bool calm) {
    setState(() {
      _over = code;
      _calm = calm;
    });
    _settle();
  }

  @override
  Widget build(BuildContext context) {
    final text = context.app.text;
    final tones = Tones.of(context);
    final question = widget.question;
    final other = switch (_over) {
      final code? => question.other(code),
      null => question.unknown,
    };
    return Stack(
      children: [
        Positioned(
          left: question.own.at.dx,
          top: question.own.at.dy,
          child: WordButton(
            onTap: widget.onOwn,
            ink: tones.on,
            label: question.own.text,
            builder: (context, hover, down) =>
                _Lettering(question.own.text, size: question.own.size),
          ),
        ),
        Positioned.fromRect(
          rect: Question.swap,
          child: DrawnIcon(Drawn.swap, size: 88, color: tones.skin),
        ),
        Positioned(
          left: other.at.dx,
          top: other.at.dy,
          child: Ink(
            color: _over == null ? tones.skin : tones.label,
            child: _Lettering(other.text, size: other.size),
          ),
        ),
        for (final (index, code) in question.codes.indexed)
          Positioned.fromRect(
            rect: question.key(index),
            child: AnimatedBuilder(
              animation: _nudge,
              builder: (context, child) => Transform.translate(
                offset: Offset(0, _lift(index)),
                child: child,
              ),
              child: MouseRegion(
                opaque: false,
                onEnter: (_) => _hover(code, true),
                onExit: (_) => _hover(null, false),
                child: Slab(
                  kind: keyKind(context, depth: 14, strong: true),
                  label: shortLanguage(text, code),
                  onTap: () => widget.onChoose(code),
                  child: Center(
                    child: _Lettering(
                      shortLanguage(text, code),
                      size: question.keySize(index),
                    ),
                  ),
                ),
              ),
            ),
          ),
        Positioned.fromRect(
          rect: Question.more,
          child: MouseRegion(
            opaque: false,
            onEnter: (_) => _hover(null, true),
            onExit: (_) => _hover(null, false),
            child: Slab(
              kind: keyKind(context, depth: 7),
              label: text('first_run.more'),
              onTap: widget.onMore,
              child: Center(
                child: _Lettering(text('first_run.more'), size: 24),
              ),
            ),
          ),
        ),
      ],
    );
  }
}

enum _Grid { own, other }

class _LanguageGrid extends StatefulWidget {
  const _LanguageGrid({
    super.key,
    required this.grid,
    required this.own,
    required this.onChosen,
    required this.onClose,
  });

  final _Grid grid;
  final String own;
  final ValueChanged<String> onChosen;
  final VoidCallback onClose;

  @override
  State<_LanguageGrid> createState() => _LanguageGridState();
}

class _LanguageGridState extends State<_LanguageGrid>
    with SingleTickerProviderStateMixin {
  static const _rows = 7;

  late final _enter = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 260),
  )..forward();
  late final _slide = _enter.drive(CurveTween(curve: Ease.cubic));

  @override
  void dispose() {
    _enter.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final text = context.app.text;
    final tones = Tones.of(context);
    final own = widget.grid == _Grid.own;
    final codes = inReadingOrder(text, [
      for (final code in text.languages)
        if (own || code != widget.own) code,
    ]);
    return AnimatedBuilder(
      animation: _slide,
      builder: (context, child) => Opacity(
        opacity: _slide.value,
        child: Transform.translate(
          offset: Offset(0, 40 * (1 - _slide.value)),
          child: child,
        ),
      ),
      child: GestureDetector(
        behavior: HitTestBehavior.opaque,
        onTap: widget.onClose,
        child: ColoredBox(
          color: tones.bg,
          child: Stack(
            children: [
              Positioned(
                left: 64,
                top: 64,
                child: Row(
                  spacing: 18,
                  children: [
                    Ink(
                      color: own ? tones.primary : tones.on,
                      child: _Lettering(
                        shortLanguage(text, widget.own),
                        size: 56,
                      ),
                    ),
                    DrawnIcon(Drawn.swap, size: 52, color: tones.skin),
                    Ink(
                      color: own ? tones.skin : tones.primary,
                      child: const _Lettering('?', size: 56),
                    ),
                  ],
                ),
              ),
              Positioned(
                left: 64,
                top: 170,
                right: 48,
                bottom: 40,
                child: Row(
                  spacing: 20,
                  children: [
                    for (var column = 0; column < 5; column++)
                      Expanded(
                        child: Column(
                          children: [
                            for (var row = 0; row < _rows; row++)
                              Expanded(
                                child: switch (codes.elementAtOrNull(
                                  column * _rows + row,
                                )) {
                                  final code? => WordButton(
                                    onTap: () => widget.onChosen(code),
                                    ink: tones.on,
                                    label: text.language(code),
                                    builder: (context, hover, down) => Align(
                                      alignment: Alignment.centerLeft,
                                      child: FitText(
                                        text.language(code),
                                        size: 30,
                                        height: 1.2,
                                      ),
                                    ),
                                  ),
                                  null => const SizedBox(),
                                },
                              ),
                          ],
                        ),
                      ),
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
