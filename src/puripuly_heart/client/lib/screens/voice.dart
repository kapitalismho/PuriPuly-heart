import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../app/stage.dart';
import '../core/protocol.dart';
import '../covers/voice_cover.dart';
import '../ui/covered.dart';
import '../ui/fonts.dart';
import '../ui/gesture_art.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/press.dart';
import '../ui/rise.dart';
import '../ui/stroke_text.dart';
import '../ui/tokens.dart';
import 'flat_tile.dart';

const _enabled = 'voice_input.enabled';
const _handKey = 'voice_input.hand';
const _volumeKey = 'voice_input.sound_volume';
const _mutedKey = 'voice_input.sound_muted';
const _hapticsKey = 'voice_input.haptics';
const _guideKey = 'voice_input.guide_seen';

const _tileWidth = 240.0;
const _gap = 16.0;
const _cutsWidth = 848.0;
const _height = 689.0;
const _wideShare = 1.6;
const _pictureWidth = 272.0;
const _pictureTop = 96.0;
const _personScale = .46;
const _personY = 200.0;
const _titleLeft = 24.0;
const _exampleWidth = 228.0;
const _exampleRoom = 240.0;
const _resultWidth = 318.0;
const _footRoom = 322.0;
const _volumes = [0, 30, 70, 100];

enum _Phase { idle, listening, live, kept }

List<double> _widths(bool wide) {
  const room = _cutsWidth - 2 * _gap;
  final share = room / (2 + (wide ? _wideShare : 1));
  return [share, share, share * (wide ? _wideShare : 1)];
}

double _personX(bool right) => _pictureWidth / 2 + (right ? -8 : 8);

class VoiceScreen extends StatefulWidget {
  const VoiceScreen({super.key});

  @override
  State<VoiceScreen> createState() => _VoiceScreenState();
}

class _VoiceScreenState extends State<VoiceScreen>
    with TickerProviderStateMixin {
  late final AppModel _app = context.app;
  late final _hold = EndlessMotion(vsync: this, duration: holdCycle);
  late final _turn = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 640),
    value: 1,
  );
  late final _pop = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 230),
    value: 1,
  );
  late final _buzz = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 280),
    value: 1,
  );
  Timer? _exampleTimer;
  Timer? _liveTimer;
  _Phase _phase = _Phase.idle;
  String? _seen;
  bool _on = false;
  bool _right = false;
  bool _fresh = false;
  int _example = 0;

  @override
  void initState() {
    super.initState();
    final voice = _app.core.voiceControl.value;
    _seen = voice?.result?.id;
    _on = _app.core.settings.flag(_enabled);
    _right = _app.core.settings.text(_handKey) == 'right';
    _phase = _resting(voice);
    if (voice != null && voice.phase != VoiceControlStatePhase.idle) {
      _phase = _Phase.listening;
    }
    if (!_on) {
      _phase = _Phase.idle;
    }
    _app.core.voiceControl.addListener(_heard);
    _app.live.addListener(_changed);
    _play();
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (mounted) {
        _app.preview?.voice(notice: _introduce, replay: _replay);
      }
    });
  }

  @override
  void dispose() {
    _app.core.voiceControl.removeListener(_heard);
    _app.live.removeListener(_changed);
    _exampleTimer?.cancel();
    _liveTimer?.cancel();
    _hold.dispose();
    _turn.dispose();
    _pop.dispose();
    _buzz.dispose();
    super.dispose();
  }

  _Phase _resting(VoiceControlState? voice) =>
      voice?.result == null ? _Phase.idle : _Phase.kept;

  void _play() {
    if (_on && _exampleTimer == null) {
      _hold.play();
      _exampleTimer = Timer.periodic(const Duration(seconds: 4), (_) {
        setState(() => _example++);
      });
    } else if (!_on && _exampleTimer != null) {
      _exampleTimer!.cancel();
      _exampleTimer = null;
      _hold
        ..rest()
        ..value = 0;
    }
  }

  void _heard() {
    final voice = _app.core.voiceControl.value;
    final result = voice?.result;
    setState(() {
      if (!_on) {
        return;
      }
      if (voice != null && voice.phase != VoiceControlStatePhase.idle) {
        _liveTimer?.cancel();
        _phase = _Phase.listening;
      } else if (result != null && result.id != _seen) {
        _phase = _Phase.live;
        _fresh = true;
        _liveTimer?.cancel();
        _liveTimer = Timer(const Duration(seconds: 3), () {
          setState(() => _phase = _Phase.kept);
        });
      } else if (_phase == _Phase.listening || result == null) {
        _liveTimer?.cancel();
        _phase = _resting(voice);
      }
      _seen = result?.id;
    });
  }

  void _changed() {
    final on = _app.core.settings.flag(_enabled);
    final right = _app.core.settings.text(_handKey) == 'right';
    if (on != _on) {
      _on = on;
      if (!on) {
        _liveTimer?.cancel();
        _phase = _Phase.idle;
      }
      _play();
    }
    if (right != _right) {
      _right = right;
      _turn.forward(from: 0);
      _pop.forward(from: 0);
    }
    setState(() {});
  }

  void _press() {
    final settings = _app.core.settings;
    if (_on) {
      _app.change({_enabled: false});
    } else if (settings.flag(_guideKey)) {
      _app.change({_enabled: true});
    } else {
      _introduce();
    }
  }

  void _introduce() => _app.nav.open(
    VoiceNotice(
      right: () => _right,
      landing: _landing,
      onAccept: () {
        _example = 0;
        _app.change({_enabled: true, _guideKey: true});
      },
    ),
  );

  void _replay() {
    final phrases = voicePhrases(_app.text);
    _app.nav.open(
      VoiceReplay(
        right: _right,
        landing: _landing,
        origin: _sheets().last,
        phrase: phrases[_example % phrases.length],
      ),
    );
  }

  List<Sheet> _sheets() {
    final tones = Tones.of(context);
    var left = contentLeft + _tileWidth + _gap;
    final sheets = [
      Sheet(
        const Rect.fromLTWH(contentLeft, contentTop, _tileWidth, _height),
        panelRadius,
        tones.active,
      ),
    ];
    for (final (index, width) in _widths(_phase != _Phase.idle).indexed) {
      sheets.add(
        Sheet(
          Rect.fromLTWH(left, contentTop, width, _height),
          panelRadius,
          index == 2 && _hot ? tones.primary : tones.surface,
        ),
      );
      left += width + _gap;
    }
    return sheets;
  }

  VoiceLanding _landing() {
    final sheets = _sheets();
    final head = sheets[1].rect;
    return (
      sheets: sheets,
      person: Offset(
        head.left + (head.width - _pictureWidth) / 2 + _personX(_right),
        contentTop + _pictureTop + _personY,
      ),
      personScale: _personScale,
    );
  }

  bool get _hot => _phase == _Phase.listening || _phase == _Phase.live;

  void _turnSound() {
    final settings = _app.core.settings;
    final volume = settings.number(_volumeKey).toInt();
    final level = (_level(volume, settings.flag(_mutedKey)) + 1) % 4;
    _app.change({
      _mutedKey: level == 0,
      if (level > 0) _volumeKey: _volumes[level],
    });
  }

  static int _level(int volume, bool muted) => muted || volume <= 0
      ? 0
      : volume <= 40
      ? 1
      : volume <= 80
      ? 2
      : 3;

  @override
  Widget build(BuildContext context) => FlatType(
    child: Board(
      panels: [
        PanelSpec(
          id: 'voice',
          box: const Rect.fromLTWH(0, 0, _tileWidth, _height),
          child: FlatTile('VOICE', Icons$.hubVoice, on: _on, onTap: _press),
        ),
        PanelSpec(
          id: 'cuts',
          box: const Rect.fromLTWH(_tileWidth + _gap, 0, _cutsWidth, _height),
          clip: true,
          child: _cuts(context),
        ),
      ],
    ),
  );

  Widget _cuts(BuildContext context) {
    final text = _app.text;
    final tones = Tones.of(context);
    final settings = _app.core.settings;
    final narrow = _widths(true).first;
    final names = [
      for (final step in const ['head', 'hold', 'speak'])
        text('settings.voice.step.$step'),
    ];
    final style = flatStyle(context);
    final titleSize = evenSize(
      names,
      style,
      width: narrow - _titleLeft - 16,
      size: 44,
    );
    final sound = text('settings.voice.sound');
    final left = text('settings.voice.hand.left');
    final right = text('settings.voice.hand.right');
    final haptics = text('settings.voice.haptics');
    final labelSize = evenSize(
      [left, right, '$sound ${_volumes.last}', haptics],
      style,
      width: narrow - 2 * (20 + 14),
      size: 26,
    );
    final volume = settings.number(_volumeKey).toInt();
    final level = _level(volume, settings.flag(_mutedKey));
    final buzzes = settings.flag(_hapticsKey);
    final ink = GestureInk.onSurface(tones);

    Widget key(String label, bool on, VoidCallback onTap) =>
        KeyCap(label, textSize: labelSize, on: on, onTap: onTap);
    Widget keys(List<Widget> keys) => Positioned(
      left: 20,
      right: 20,
      bottom: 32,
      child: Column(spacing: 20, children: keys),
    );
    Widget picture(CustomPainter painter, {VoidCallback? onTap}) => Positioned(
      left: 0,
      right: 0,
      top: _pictureTop,
      bottom: 0,
      child: OverflowBox(
        alignment: Alignment.topCenter,
        minWidth: _pictureWidth,
        maxWidth: _pictureWidth,
        child: Pressable(
          focusable: false,
          onTap: onTap,
          builder: (context, hover, down) =>
              CustomPaint(size: Size.infinite, painter: painter),
        ),
      ),
    );

    final layers = [
      [
        picture(
          _HeadPainter(turn: _turn, right: _right, ink: ink),
          onTap: () => _app.change({_handKey: _right ? 'left' : 'right'}),
        ),
        keys([
          key(left, !_right, () => _app.change({_handKey: 'left'})),
          key(right, _right, () => _app.change({_handKey: 'right'})),
        ]),
      ],
      [
        picture(
          HoldPainter(
            clock: _hold,
            ink: ink,
            center: const Offset(_pictureWidth / 2, 200),
            scale: 1.25,
            ringRadius: 130,
            level: level,
            haptics: buzzes,
            right: _right,
            pop: _pop,
            buzz: _buzz,
          ),
        ),
        keys([
          key(level > 0 ? '$sound $volume' : sound, level > 0, _turnSound),
          key(haptics, buzzes, () {
            _app.change({_hapticsKey: !buzzes});
            if (!buzzes) {
              _buzz.forward(from: 0);
            }
          }),
        ]),
      ],
      _speak(context, style),
    ];

    final widths = _on
        ? _widths(_phase != _Phase.idle)
        : List.filled(3, _cutsWidth / 3);
    var at = 0.0;
    return Stack(
      clipBehavior: Clip.none,
      children: [
        for (final (index, width) in widths.indexed)
          AnimatedPositioned(
            key: ValueKey(index),
            duration: const Duration(milliseconds: 480),
            curve: Curves.easeOutCubic,
            left: (() {
              final left = at;
              at += width + (_on ? _gap : 0);
              return left;
            })(),
            top: 0,
            width: width,
            height: _height,
            child: AnimatedContainer(
              duration: const Duration(milliseconds: 300),
              curve: Curves.easeOut,
              clipBehavior: Clip.antiAlias,
              decoration: BoxDecoration(
                color: index == 2 && _on && _hot
                    ? tones.primary
                    : tones.surface,
                borderRadius: BorderRadius.horizontal(
                  left: Radius.circular(_on || index == 0 ? panelRadius : 0),
                  right: Radius.circular(_on || index == 2 ? panelRadius : 0),
                ),
              ),
              child: IgnorePointer(
                ignoring: !_on,
                child: ExcludeFocus(
                  excluding: !_on,
                  child: AnimatedOpacity(
                    duration: const Duration(milliseconds: 250),
                    curve: Curves.easeOut,
                    opacity: _on ? 1 : 0,
                    child: Stack(
                      children: [
                        ...layers[index],
                        Positioned(
                          left: _titleLeft,
                          top: 22,
                          child: Text(
                            names[index],
                            softWrap: false,
                            style: style.copyWith(
                              fontSize: titleSize,
                              height: 1.1,
                              color: index == 2 && _hot
                                  ? tones.onPrimary
                                  : tones.on,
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
        Positioned.fill(
          child: IgnorePointer(
            child: AnimatedOpacity(
              duration: const Duration(milliseconds: 300),
              curve: Curves.easeOut,
              opacity: _on ? 0 : 1,
              child: Center(
                child: Text(
                  'Zzz...',
                  style: style.copyWith(fontSize: 72, color: tones.label),
                ),
              ),
            ),
          ),
        ),
      ],
    );
  }

  List<Widget> _speak(BuildContext context, TextStyle style) {
    final tones = Tones.of(context);
    final voice = _app.core.voiceControl.value;
    final problem = voice?.problem;
    final phrases = problem == null
        ? [for (final phrase in voicePhrases(_app.text)) phrase.said]
        : [_app.text.message(problem)];
    final turn = problem == null ? _example : 0;
    final phrase = phrases[turn % phrases.length];
    final result = voice?.result;

    Widget link(String shown, double size, Color color, double height) =>
        Pressable(
          onTap: problem == null ? _replay : null,
          label: phrase,
          builder: (context, hover, down) => Text(
            shown,
            style: style.copyWith(
              fontSize: size,
              height: height,
              color: hover && problem == null ? tones.primary : color,
            ),
          ),
        );

    final Widget body;
    if (_phase == _Phase.listening) {
      body = VoiceBars(
        key: const ValueKey('bars'),
        unit: 15,
        gap: 16 / 15,
        color: tones.onPrimary,
        shape: const [22 / 3, 22 / 3, 22 / 3, 22 / 3, 22 / 3, 22 / 3, 22 / 3],
        levels: const [1, .5, .16, .6],
        resting: voice?.phase == VoiceControlStatePhase.heard,
      );
    } else if (_phase == _Phase.idle || result == null) {
      final size = evenSize(
        phrases,
        style,
        width: _exampleWidth,
        size: 44,
        lines: 4,
        room: _exampleRoom,
      );
      body = Rise(
        key: ValueKey('phrase-$turn'),
        animate: turn > 0,
        by: 14,
        child: link(
          wrapRows(phrase, _exampleWidth / size).join('\n'),
          size,
          problem == null ? tones.on : tones.label,
          1.3,
        ),
      );
    } else {
      final command = _app.core.live.value?.voiceCommand;
      body = _Result(
        key: ValueKey(result.id),
        result: result,
        heard: command?.id == result.id ? command?.text : null,
        live: _phase == _Phase.live,
        animate: _fresh,
      );
    }
    final foot = lineSize(
      phrase,
      style,
      width: _resultWidth,
      size: 26,
      room: _footRoom,
    );
    return [
      Positioned(
        left: _titleLeft,
        top: 110,
        bottom: 110,
        width: _resultWidth,
        child: Align(alignment: Alignment.centerLeft, child: body),
      ),
      Positioned(
        left: _titleLeft,
        right: 16,
        bottom: 20,
        child: Visibility(
          visible: _phase == _Phase.kept,
          child: Rise(
            key: ValueKey(turn),
            animate: turn > 0,
            by: 10,
            child: link(phrase, foot, tones.label, 1.25),
          ),
        ),
      ),
    ];
  }
}

class _HeadPainter extends CustomPainter {
  _HeadPainter({required this.turn, required this.right, required this.ink})
    : super(repaint: turn);

  final Animation<double> turn;
  final bool right;
  final GestureInk ink;

  @override
  void paint(Canvas canvas, Size size) {
    final now = turn.value * .64;
    final lowering = now < .19;
    final lowered = during(now, 0, .19, Curves.easeIn);
    final risen = during(now, .22, .42, Curves.easeOutBack);
    final moved = during(now, .19, .42, Curves.easeOutBack);
    final old = _personX(!right);
    final x = lowering ? old : old + (_personX(right) - old) * moved;
    paintPerson(
      canvas,
      Offset(x, _personY),
      _personScale,
      ink,
      PersonPose(
        raised: lowering ? 1 - lowered : risen,
        hand: lowering ? 1 - lowered : risen,
      ),
      right: lowering ? !right : right,
    );
  }

  @override
  bool shouldRepaint(_HeadPainter old) =>
      old.right != right || old.ink.ground != ink.ground;
}

class _Result extends StatelessWidget {
  const _Result({
    super.key,
    required this.result,
    required this.heard,
    required this.live,
    required this.animate,
  });

  final VoiceOutcome result;
  final String? heard;
  final bool live;
  final bool animate;

  static const _cap = 84.0;
  static const _small = 28.0;
  static const _between = 16.0;

  static FittedRows _rows(String text, TextStyle style) =>
      (_resultWidth / (ems(text) + .24)).floor() >= 34
      ? (
          rows: [text],
          size: lineSize(
            text,
            style,
            width: _resultWidth,
            size: _cap,
            margin: .24,
          ),
        )
      : fitRows(text, style, width: _resultWidth * .97, size: _cap, lines: 2);

  static String _wrapped(String text, TextStyle style, double room) {
    const widest = _resultWidth / _small;
    for (var limit = widest; limit > widest * .6; limit -= .25) {
      final rows = wrapRows(text, limit);
      if (rows.take(3).every((row) => textWidth(row, style, _small) <= room)) {
        return rows.join('\n');
      }
    }
    return keepWords(text);
  }

  @override
  Widget build(BuildContext context) {
    final text = context.app.text;
    final tones = Tones.of(context);
    final base = flatStyle(context);
    final quiet = live ? tones.onPrimary.withValues(alpha: .85) : tones.label;

    Widget small(
      String shown, {
      TextStyle? said,
      double left = 0,
      double top = 0,
    }) {
      final style = (said ?? base).copyWith(
        fontSize: _small,
        height: 1.3,
        color: quiet,
      );
      return Padding(
        padding: EdgeInsets.only(left: left, top: top),
        child: Text(
          _wrapped(shown, style, _resultWidth - left),
          maxLines: 3,
          overflow: TextOverflow.ellipsis,
          semanticsLabel: shown,
          style: style,
        ),
      );
    }

    final note = result.note == null ? null : text.any(result.note!);
    final lines = [
      for (final line in result.lines)
        (
          line: line,
          reason: line.reason == null ? null : text.any(line.reason!),
          fitted: _rows(text.any(line.text), base),
        ),
    ];
    final said = heard == null
        ? null
        : text('settings.voice.quote', {'text': heard});
    var taken = _between;
    if (said != null) {
      final rows = (ems(said) * _small / _resultWidth + .2).ceil();
      taken += math.min(3, rows) * _small * 1.3;
    }
    final notes =
        lines.where((item) => item.reason != null).length +
        (note == null ? 0 : 1);
    final count =
        lines.fold(0, (sum, item) => sum + item.fitted.rows.length) +
        notes * .6;
    final cap = math.min(_cap, (440 - taken) / count / 1.34).floorToDouble();
    final smallest = lines.fold(
      cap,
      (size, item) => math.min(size, item.fitted.size),
    );
    final mixed = lines.any((item) => item.line.kind != 'failed');
    var drawn = 0;
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        if (said != null) ...[
          small(said, said: flatStyle(context, said: said)),
          const SizedBox(height: _between),
        ],
        for (final (index, item) in lines.indexed) ...[
          Builder(
            builder: (context) {
              final failed = item.line.kind == 'failed';
              final even = lines.length > 3 || (mixed && failed);
              final size = [
                cap,
                item.fitted.size,
                (smallest * (even ? 1 : 1.35)).floorToDouble(),
              ].reduce(math.min);
              final color = live
                  ? tones.onPrimary.withValues(alpha: failed ? .78 : 1)
                  : (failed ? tones.label : tones.on);
              final marked =
                  item.line.kind == 'applied' || item.line.kind == 'noop';
              return Padding(
                padding: EdgeInsets.only(
                  left: strokeInset(size),
                  top: index > 0 ? (cap * .17).roundToDouble() : 0,
                ),
                child: Column(
                  spacing: (size * .08).roundToDouble(),
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    for (final row in item.fitted.rows)
                      StrokeText(
                        row,
                        size: size,
                        color: color,
                        animate: animate,
                        delay: Duration(milliseconds: 120 + 90 * drawn++),
                        stroke: marked
                            ? Stroke.under(
                                size,
                                line: item.line.kind == 'noop',
                                color: live
                                    ? tones.onPrimary.withValues(alpha: .34)
                                    : tones.primary.withValues(alpha: .38),
                              )
                            : null,
                      ),
                  ],
                ),
              );
            },
          ),
          if (item.reason case final reason?) small(reason, left: 6, top: 6),
        ],
        if (note != null) ...[const SizedBox(height: _between), small(note)],
      ],
    );
  }
}
