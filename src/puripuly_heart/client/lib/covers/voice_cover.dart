import 'dart:math' as math;

import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../app/nav.dart';
import '../core/catalog.dart';
import '../ui/gesture_art.dart';
import '../ui/stroke_text.dart';
import '../ui/tokens.dart';
import 'bento.dart';

typedef VoicePhrase = ({String said, String done});

List<VoicePhrase> voicePhrases(Catalog text) {
  final language = text(text.locale == 'ja' ? 'language.ko' : 'language.ja');
  String quoted(String key) =>
      text('settings.voice.quote', {'text': text('settings.voice.say.$key')});
  return [
    (said: quoted('preset'), done: text('voice.feedback.preset', {'slot': 2})),
    (
      said: quoted('captions'),
      done: text('voice.feedback.control.captions.on'),
    ),
    (
      said: quoted('language'),
      done: text('voice.feedback.self_target', {'language': language}),
    ),
    (said: quoted('off'), done: text('settings.voice.all_off')),
  ];
}

final class Sheet {
  const Sheet(this.rect, this.radius, this.color);

  final Rect rect;
  final double radius;
  final Color color;

  static Sheet lerp(Sheet a, Sheet b, double t) => Sheet(
    Rect.lerp(a.rect, b.rect, t)!,
    a.radius + (b.radius - a.radius) * t,
    Color.lerp(a.color, b.color, t)!,
  );

  void paint(Canvas canvas) => canvas.drawRRect(
    RRect.fromRectAndRadius(rect, Radius.circular(math.max(0, radius))),
    Paint()..color = color,
  );
}

typedef VoiceLanding = ({
  List<Sheet> sheets,
  Offset person,
  double personScale,
});

final class VoiceNotice extends CoverPage {
  const VoiceNotice({
    required this.right,
    required this.landing,
    required this.onAccept,
  });

  final bool Function() right;
  final VoiceLanding Function() landing;
  final VoidCallback onAccept;

  @override
  String get name => 'voice-notice';

  @override
  bool get once => true;

  @override
  bool get bare => true;

  @override
  Widget build(BuildContext context) => _Notice(this);
}

final class VoiceReplay extends CoverPage {
  const VoiceReplay({
    required this.right,
    required this.landing,
    required this.origin,
    required this.phrase,
  });

  final bool right;
  final VoiceLanding Function() landing;
  final Sheet origin;
  final VoicePhrase phrase;

  @override
  String get name => 'voice-replay';

  @override
  bool get once => true;

  @override
  bool get bare => true;

  @override
  Widget build(BuildContext context) => VoiceIntro(
    origin: origin,
    right: right,
    phrase: phrase,
    landing: landing,
    onDone: () => context.app.nav.close(page: this),
  );
}

class _Notice extends StatefulWidget {
  const _Notice(this.page);

  final VoiceNotice page;

  @override
  State<_Notice> createState() => _NoticeState();
}

class _NoticeState extends State<_Notice> with SingleTickerProviderStateMixin {
  static const _start = BentoCell(9, 4, 7, 4);

  late final _hold = AnimationController(vsync: this, duration: holdCycle);
  bool _playing = false;
  bool _covered = false;

  @override
  void initState() {
    super.initState();
    Future.delayed(const Duration(milliseconds: 700), () {
      if (mounted) {
        _hold.repeat();
      }
    });
  }

  @override
  void dispose() {
    _hold.dispose();
    super.dispose();
  }

  void _accept() {
    if (!_playing) {
      setState(() => _playing = true);
      widget.page.onAccept();
    }
  }

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    final text = app.text;
    final tones = Tones.of(context);
    final ink = GestureInk.onSurface(tones);
    const say = BentoCell(1, 8, 7, 6);
    return Stack(
      fit: StackFit.expand,
      children: [
        if (!_covered)
          Bento(
            start: _start,
            later: const BentoCell(9, 4, 11, 2),
            onStart: _accept,
            onLater: () => app.nav.close(page: widget.page),
            tiles: [
              BentoTile(
                const BentoCell(1, 4, 1, 6),
                text: text('settings.voice.notice.head'),
                lines: 1,
                art: [CustomPaint(painter: _PersonPicture(ink))],
              ),
              BentoTile(
                const BentoCell(5, 4, 1, 6),
                text: text('settings.voice.step.hold'),
                lines: 1,
                art: [
                  CustomPaint(
                    painter: HoldPainter(
                      clock: _hold,
                      ink: ink,
                      center: const Offset(190, 250),
                      scale: 1.4,
                      ringRadius: 118 * 1.4,
                      reach: .95,
                    ),
                  ),
                ],
              ),
              BentoTile(
                say,
                primary: true,
                art: [
                  Positioned(
                    right: 38,
                    top: 34,
                    child: VoiceBars(unit: 7, color: tones.onPrimary),
                  ),
                  Positioned(
                    left: 30,
                    right: 30,
                    bottom: 28,
                    child: _PhraseRoll(width: say.rect.width - 60),
                  ),
                ],
              ),
              BentoTile(
                const BentoCell(9, 4, 1, 6),
                text: text('settings.voice.notice.chat'),
                art: [
                  Positioned(
                    right: 26,
                    bottom: 24,
                    child: ChatOff(size: 190, color: tones.label),
                  ),
                ],
              ),
            ],
          ),
        if (_playing)
          VoiceIntro(
            origin: Sheet(_start.rect, 24, tones.primary),
            right: widget.page.right(),
            phrase: voicePhrases(text).first,
            landing: widget.page.landing,
            onCovered: () => setState(() => _covered = true),
            onDone: () => app.nav.close(page: widget.page),
          ),
      ],
    );
  }
}

class _PersonPicture extends CustomPainter {
  const _PersonPicture(this.ink);

  final GestureInk ink;

  @override
  void paint(Canvas canvas, Size size) =>
      paintPerson(canvas, const Offset(192, 232), .64, ink, const PersonPose());

  @override
  bool shouldRepaint(_PersonPicture old) => old.ink.ground != ink.ground;
}

class _PhraseRoll extends StatefulWidget {
  const _PhraseRoll({required this.width});

  final double width;

  @override
  State<_PhraseRoll> createState() => _PhraseRollState();
}

class _PhraseRollState extends State<_PhraseRoll>
    with SingleTickerProviderStateMixin {
  late final _clock = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 3000),
  );
  int _index = 0;

  @override
  void initState() {
    super.initState();
    _clock.addStatusListener((status) {
      if (status == AnimationStatus.completed) {
        setState(() => _index++);
        _clock.forward(from: 0);
      }
    });
    Future.delayed(const Duration(milliseconds: 800), () {
      if (mounted) {
        _clock.forward();
      }
    });
  }

  @override
  void dispose() {
    _clock.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final phrases = voicePhrases(context.app.text);
    final phrase = phrases[_index % phrases.length];
    final style = DefaultTextStyle.of(context).style;
    final ink = Tones.of(context).onPrimary;
    final size = math.min(
      86.0,
      widget.width / (textWidth(phrase.done, style, 100) / 100 + .24),
    );
    return AnimatedBuilder(
      animation: _clock,
      builder: (context, child) {
        final now = _clock.value * 3;
        final entered = during(now, .03, .2, Curves.easeOutCubic);
        final left = during(now, 2.8, .15, Curves.easeOut);
        return Opacity(
          opacity: entered * (1 - left),
          child: FractionalTranslation(
            translation: Offset(0, .12 * (1 - entered) - .1 * left),
            child: child,
          ),
        );
      },
      child: Column(
        key: ValueKey(_index),
        mainAxisSize: MainAxisSize.min,
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            phrase.said,
            softWrap: false,
            style: style.copyWith(
              fontSize: fitRows(
                phrase.said,
                style,
                width: widget.width,
                size: 48,
              ).size,
              color: ink,
            ),
          ),
          Padding(
            padding: EdgeInsets.only(top: 24, left: size * .12),
            child: StrokeText(
              phrase.done,
              size: size,
              color: ink,
              delay: Duration(milliseconds: _index == 0 ? 1250 : 450),
              stroke: Stroke.under(size, color: ink.withValues(alpha: .34)),
            ),
          ),
        ],
      ),
    );
  }
}

const _scale = 1.1;
const _centerY = 310.0;
const _zoom = 1.6;
const _edge = 64.0;
const _wordWidth = 480.0;
const _window = Rect.fromLTWH(0, 0, designWidth, designHeight);

final class _Camera {
  const _Camera(this.scale, this.offset);

  static const still = _Camera(1, Offset.zero);

  final double scale;
  final Offset offset;

  static _Camera lerp(_Camera a, _Camera b, double t) => _Camera(
    a.scale + (b.scale - a.scale) * t,
    Offset.lerp(a.offset, b.offset, t)!,
  );
}

final class _Word {
  _Word(this.painter, this.at, {required this.show, required this.hide});

  final TextPainter painter;
  final Offset at;
  final double show;
  final double hide;
}

final class _Letter {
  _Letter(this.painter, this.at, this.from, this.start);

  final TextPainter painter;
  final Offset at;
  final Offset from;
  final double start;
}

class VoiceIntro extends StatefulWidget {
  const VoiceIntro({
    super.key,
    required this.origin,
    required this.right,
    required this.phrase,
    required this.landing,
    required this.onDone,
    this.onCovered,
  });

  final Sheet origin;
  final bool right;
  final VoicePhrase phrase;
  final VoiceLanding Function() landing;
  final VoidCallback onDone;
  final VoidCallback? onCovered;

  @override
  State<VoiceIntro> createState() => _VoiceIntroState();
}

class _VoiceIntroState extends State<VoiceIntro> with TickerProviderStateMixin {
  late final _clock = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 8350),
  );
  late final _land = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 820),
  );
  _Script? _script;
  VoiceLanding? _landing;
  bool _covered = false;

  @override
  void initState() {
    super.initState();
    _clock
      ..addListener(() {
        if (!_covered && _clock.value * 8.35 >= .56) {
          _cover();
        }
      })
      ..addStatusListener((status) {
        if (status == AnimationStatus.completed) {
          _start();
        }
      })
      ..forward();
    _land.addStatusListener((status) {
      if (status == AnimationStatus.completed) {
        widget.onDone();
      }
    });
  }

  void _cover() {
    if (!_covered) {
      _covered = true;
      widget.onCovered?.call();
    }
  }

  void _start() {
    if (_landing != null) {
      return;
    }
    _clock.stop();
    _cover();
    setState(() => _landing = widget.landing());
    _land.forward();
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    _script?.dispose();
    _script = _Script(
      text: context.app.text,
      style: DefaultTextStyle.of(
        context,
      ).style.copyWith(color: Tones.of(context).onPrimary),
      right: widget.right,
      phrase: widget.phrase,
    );
  }

  @override
  void dispose() {
    _script?.dispose();
    _clock.dispose();
    _land.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => GestureDetector(
    behavior: HitTestBehavior.opaque,
    onTap: _start,
    child: CustomPaint(
      size: Size.infinite,
      painter: _IntroPainter(
        clock: _clock,
        land: _land,
        script: _script!,
        origin: widget.origin,
        right: widget.right,
        landing: _landing,
        tones: Tones.of(context),
      ),
    ),
  );
}

final class _Script {
  _Script({
    required Catalog text,
    required TextStyle style,
    required this.right,
    required VoicePhrase phrase,
  }) {
    _Word word(
      String key,
      double size,
      double top, {
      required double show,
      required double hide,
    }) {
      final fitted = fitRows(
        text(key),
        style,
        width: _wordWidth,
        size: size,
      );
      final painter = _painter(
        fitted.rows.join('\n'),
        style.copyWith(fontSize: fitted.size, height: 1.15),
      );
      return _Word(
        painter,
        Offset(right ? designWidth - _edge - painter.width : _edge, top),
        show: show,
        hide: hide,
      );
    }

    words = [
      word('settings.voice.step.head', 128, 230, show: 1.1, hide: 2.2),
      word('settings.voice.step.hold', 160, 560, show: 2.4, hide: 3.3),
      word('settings.voice.step.speak', 128, 230, show: 4.55, hide: 6.45),
    ];

    final share = textWidth(phrase.said, style, 100) / 100;
    final size = math.min(50.0, _wordWidth / share);
    final runes = [
      for (final char in phrase.said.characters)
        (char, textWidth(char, style, size)),
    ];
    final length = runes.fold(0.0, (sum, item) => sum + item.$2);
    var cursor = right ? designWidth - _edge - length : _edge;
    final mouth = Offset(center.dx, _centerY + 62 * _scale);
    letters = [
      for (final (index, (char, width)) in runes.indexed)
        _Letter(
          _painter(char, style.copyWith(fontSize: size, height: 1.3)),
          Offset(cursor, 424),
          mouth - Offset((cursor += width) - width / 2, 424 + size * .65),
          4.8 + index * 1.4 / runes.length,
        ),
    ];

    final doneShare = textWidth(phrase.done, style, 100) / 100;
    doneSize = math.min(128, _wordWidth / (doneShare + .24));
    final painter = _painter(
      phrase.done,
      style.copyWith(fontSize: doneSize, height: strokeHeight),
    );
    done = _Word(
      painter,
      Offset(right ? designWidth - _edge - painter.width : _edge, 330),
      show: 6.85,
      hide: double.infinity,
    );
  }

  final bool right;
  late final List<_Word> words;
  late final List<_Letter> letters;
  late final _Word done;
  late final double doneSize;

  Offset get center => Offset(right ? designWidth - 850 : 850, _centerY);

  Offset get hand =>
      center +
      Offset(right ? -handAt.dx : handAt.dx, handAt.dy) * _scale;

  static TextPainter _painter(String text, TextStyle style) => TextPainter(
    text: TextSpan(text: text, style: style),
    textDirection: TextDirection.ltr,
  )..layout();

  void dispose() {
    for (final word in [...words, done]) {
      word.painter.dispose();
    }
    for (final letter in letters) {
      letter.painter.dispose();
    }
  }
}

class _IntroPainter extends CustomPainter {
  _IntroPainter({
    required this.clock,
    required this.land,
    required this.script,
    required this.origin,
    required this.right,
    required this.landing,
    required this.tones,
  }) : super(repaint: Listenable.merge([clock, land]));

  final Animation<double> clock;
  final Animation<double> land;
  final _Script script;
  final Sheet origin;
  final bool right;
  final VoiceLanding? landing;
  final Tones tones;

  static double _glide(double now, double start, double length) =>
      during(now, start, length, Curves.easeInOutCubic);

  double _raised(double now) =>
      during(now, 1, .65, Curves.easeOutBack) * (1 - _glide(now, 6.55, .6));

  _Camera _camera(double now) {
    final close = _Camera(
      _zoom,
      Offset(right ? designWidth - 660 : 660, 380) - script.hand * _zoom,
    );
    return now < 4.4
        ? _Camera.lerp(_Camera.still, close, _glide(now, 2.2, .6))
        : _Camera.lerp(close, _Camera.still, _glide(now, 4.4, .6));
  }

  double _nod(double now) {
    final at = (now - 4.8) / .25;
    if (at <= 0 || at >= 6) {
      return 0;
    }
    final t = Curves.easeInOut.transform(at - at.floor());
    return at.floor().isEven ? t : 1 - t;
  }

  void _word(
    Canvas canvas,
    _Word word,
    double now,
    double leave, {
    void Function(Canvas canvas, Size size)? under,
  }) {
    if (now < word.show + .03) {
      return;
    }
    final entered = during(now, word.show + .03, .38, Curves.easeOutBack);
    final left = math.max(during(now, word.hide, .2, Curves.easeIn), leave);
    final size = word.painter.size;
    final shown = (entered * (1 - left)).clamp(0.0, 1.0);
    if (shown <= 0) {
      return;
    }
    final at = word.at + Offset(0, size.height * .4 * (1 - entered - left));
    if (shown < 1) {
      canvas.saveLayer(
        (at & size).inflate(40),
        Paint()..color = Color.fromRGBO(0, 0, 0, shown),
      );
    }
    if (under != null) {
      canvas
        ..save()
        ..translate(at.dx, at.dy);
      under(canvas, size);
      canvas.restore();
    }
    word.painter.paint(canvas, at);
    if (shown < 1) {
      canvas.restore();
    }
  }

  @override
  void paint(Canvas canvas, Size size) {
    final now = clock.value * 8.35;
    final landing = this.landing;
    final landed = land.value * .82;
    final primary = GestureInk.onPrimary(tones);
    double landAt(double start, double length, Curve curve) =>
        landing == null ? 0 : during(landed, start, length, curve);
    final settling = landAt(0, .62, Curves.easeInOutCubic);

    if (landing == null) {
      Sheet.lerp(
        origin,
        Sheet(_window, 0, tones.primary),
        during(now, .05, .48, Curves.easeOutCubic),
      ).paint(canvas);
    } else {
      final part = designWidth / landing.sheets.length;
      for (final (index, sheet) in landing.sheets.indexed) {
        Sheet.lerp(
          Sheet(
            Rect.fromLTWH(index * part, 0, part + 1, designHeight),
            0,
            tones.primary,
          ),
          sheet,
          landAt(.03 + index * .045, .62, Curves.easeInOutCubic),
        ).paint(canvas);
      }
    }

    var camera = _camera(now);
    if (landing != null) {
      final scale = landing.personScale / _scale;
      camera = _Camera.lerp(
        camera,
        _Camera(scale, landing.person - script.center * scale),
        settling,
      );
    }
    canvas
      ..save()
      ..translate(camera.offset.dx, camera.offset.dy)
      ..scale(camera.scale);
    if (landing == null) {
      paintRings(
        canvas,
        script.hand,
        100,
        tones.onPrimary,
        now - 3.32,
        level: 3,
        reach: 2.7,
      );
    }
    final below =
        700 * (1 - during(now, .4, .65, Curves.easeOutBack)) * (1 - settling);
    final raised = _raised(now);
    var pad = PadPose.at(
      now,
      pull: 2.9,
      squeeze: 3.13,
      letGo: 6.3,
      relax: 6.5,
    );
    pad = PadPose.lerp(pad, landAt(0, .21, Curves.easeOut));
    final pose = PersonPose(
      raised: raised + (1 - raised) * settling,
      nod: _nod(now) * (1 - landAt(0, .25, Curves.easeInOut)),
      pad: pad,
    );
    final at = script.center + Offset(0, below);
    final inked = landAt(.32, .3, Curves.easeInOut);
    final area = _window.inflate(600);
    void person(GestureInk ink, double shown) {
      if (shown <= 0) {
        return;
      }
      if (shown < 1) {
        canvas.saveLayer(
          area,
          Paint()..color = Color.fromRGBO(0, 0, 0, shown),
        );
      }
      paintPerson(canvas, at, _scale, ink, pose, right: right);
      if (shown < 1) {
        canvas.restore();
      }
    }

    person(primary, 1 - inked);
    person(GestureInk.onSurface(tones), inked);
    canvas.restore();

    final leave = landAt(0, .2, Curves.easeIn);
    for (final word in script.words) {
      _word(canvas, word, now, leave);
    }
    _typed(canvas, now, leave);
    _word(
      canvas,
      script.done,
      now,
      leave,
      under: (canvas, size) => paintStroke(
        canvas,
        Stroke.under(script.doneSize, color: tones.onPrimary).track(size),
        tones.onPrimary.withValues(alpha: .34),
        during(now, 7.1, .42, Curves.easeOutCubic),
      ),
    );
  }

  void _typed(Canvas canvas, double now, double leave) {
    final left = math.max(during(now, 6.75, .2, Curves.easeIn), leave);
    if (now < 4.8 || left >= 1) {
      return;
    }
    if (left > 0) {
      canvas.saveLayer(
        const Rect.fromLTWH(0, 300, designWidth, 300),
        Paint()..color = Color.fromRGBO(0, 0, 0, 1 - left),
      );
    }
    for (final letter in script.letters) {
      if (now <= letter.start) {
        continue;
      }
      final flown = during(now, letter.start, .42, Curves.easeOutCubic);
      final shown = during(now, letter.start, .15, Curves.easeOut);
      final size = letter.painter.size;
      final scale = .2 + .8 * flown;
      final center =
          letter.at +
          size.center(Offset.zero) +
          letter.from * (1 - flown) -
          Offset(0, size.height * .4 * left);
      canvas
        ..save()
        ..translate(center.dx, center.dy)
        ..scale(scale);
      if (shown < 1) {
        canvas.saveLayer(
          Rect.fromCenter(
            center: Offset.zero,
            width: size.width * 2,
            height: size.height * 2,
          ),
          Paint()..color = Color.fromRGBO(0, 0, 0, shown),
        );
      }
      letter.painter.paint(canvas, -size.center(Offset.zero));
      if (shown < 1) {
        canvas.restore();
      }
      canvas.restore();
    }
    if (left > 0) {
      canvas.restore();
    }
  }

  @override
  bool shouldRepaint(_IntroPainter old) =>
      old.landing != landing ||
      old.script != script ||
      old.tones != tones;
}
