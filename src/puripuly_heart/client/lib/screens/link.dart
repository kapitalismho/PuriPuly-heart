import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../app/stage.dart';
import '../core/link.dart';
import '../core/protocol.dart';
import '../covers/link_cover.dart';
import '../ui/fit_text.dart';
import '../ui/fonts.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/press.dart';
import '../ui/rise.dart';
import '../ui/slab.dart';
import '../ui/stroke_text.dart';
import '../ui/tokens.dart';
import 'flat_tile.dart';

const _height = 689.0;
const _width = 848.0;
const _edge = 56.0;
const _nameBox = 129.0;
const _captionTop = 137.0;
const _captionHeight = 46.0;
const _sayTop = 510.0;
const _captionSize = 34.0;
const _captionEms = 20.5;
const _swell = Duration(milliseconds: 320);

class LinkScreen extends StatefulWidget {
  const LinkScreen({super.key});

  @override
  State<LinkScreen> createState() => _LinkScreenState();
}

class _LinkScreenState extends State<LinkScreen> {
  late final AppModel _app = context.app;
  late DirectLinkState? _state = _app.core.directLink.value;
  final _said = <int, _Said>{};
  Timer? _wait;
  bool _waited = true;
  bool _busy = false;
  bool _arrived = false;

  @override
  void initState() {
    super.initState();
    for (final speech
        in _app.core.live.value?.directLink ?? const <LinkSpeech>[]) {
      (_said[speech.number] ??= _Said()).note(speech);
    }
    _app.core.directLink.addListener(_changed);
  }

  @override
  void dispose() {
    _app.core.directLink.removeListener(_changed);
    _wait?.cancel();
    super.dispose();
  }

  void _changed() {
    final next = _app.core.directLink.value;
    setState(() {
      _arrived = true;
      if (next?.active != _state?.active) {
        _waited = false;
      }
      _state = next;
      if (!(next?.passing ?? false)) {
        _wait?.cancel();
        _wait = null;
      } else if (!_waited) {
        _wait ??= Timer(const Duration(milliseconds: 1500), () {
          _wait = null;
          setState(() => _waited = true);
        });
      }
    });
  }

  Future<Reply?> _run(ClientCommand command) async {
    if (_busy) {
      return null;
    }
    setState(() => _busy = true);
    final origin = PressOrigin.current;
    final reply = await _app.core.run(command);
    if (mounted) {
      setState(() => _busy = false);
    }
    _app.report(reply, origin: origin);
    return reply;
  }

  void _press() {
    final state = _state;
    if (_busy) {
      return;
    }
    if (state?.active ?? false) {
      unawaited(_run(const DirectLinkStopCommand()));
    } else if (state?.noticeAccepted ?? false) {
      unawaited(_run(const DirectLinkStartCommand()));
    } else {
      _app.nav.open(
        LinkNotice(
          () =>
              unawaited(_run(const DirectLinkStartCommand(acceptNotice: true))),
        ),
      );
    }
  }

  Future<void> _create() async {
    final reply = await _run(const DirectLinkInviteCommand());
    if (reply?.result?['invitation'] case final String invitation) {
      await Clipboard.setData(ClipboardData(text: invitation));
    }
  }

  Future<void> _paste() async {
    final data = await Clipboard.getData(Clipboard.kTextPlain);
    await _run(DirectLinkJoinCommand(invitation: data?.text ?? ''));
  }

  void _invite() {
    if (_state?.mode == DirectLinkStateMode.manual) {
      unawaited(_create());
    } else {
      _app.nav.open(
        InviteCover(
          onCreate: () => unawaited(_create()),
          onPaste: () => unawaited(_paste()),
        ),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    return FlatType(
      child: Board(
        panels: [
          PanelSpec(
            id: 'link',
            box: const Rect.fromLTWH(0, 0, 240, _height),
            child: FlatTile(
              'LINK',
              Icons$.link,
              on: _state?.active ?? false,
              busy: _busy,
              enabled: _state?.available ?? false,
              onTap: _press,
            ),
          ),
          PanelSpec(
            id: 'people',
            box: const Rect.fromLTWH(256, 0, _width, _height),
            color: tones.surface,
            clip: true,
            child: _people(context),
          ),
        ],
      ),
    );
  }

  Widget _people(BuildContext context) {
    final state = _state;
    final text = _app.text;
    final tones = Tones.of(context);
    final asleep = !(state?.active ?? false);
    final people = state?.people ?? const <LinkPerson>[];
    final invites = state?.canInvite ?? false;
    final message = state?.message;
    final say = message == null || (state!.passing && !_waited)
        ? ''
        : text.message(message);
    final big = state?.blocked == null
        ? (asleep ? 'Zzz...' : '')
        : text.message(state!.blocked!);
    final count = people.length + (invites ? 1 : 0);
    var pitch = 196.0;
    var top = (_height - (count - 1) * pitch - _nameBox) / 2;
    final last = invites ? _nameBox : _captionTop + _captionHeight;
    if (say.isNotEmpty && top + (count - 1) * pitch + last > _sayTop) {
      pitch = 158;
      top = 48;
    }
    return Stack(
      children: [
        if (big.isNotEmpty)
          Positioned.fill(
            left: _edge,
            right: _edge,
            child: Rise(
              key: ValueKey(big),
              animate: _arrived,
              by: 21,
              duration: _swell,
              curve: Curves.easeOutBack,
              child: Align(
                alignment: asleep ? Alignment.center : Alignment.centerLeft,
                child: FitText(
                  big,
                  size: 72,
                  lines: null,
                  height: 1.3,
                  color: asleep ? tones.label : tones.on,
                ),
              ),
            ),
          ),
        for (final (index, person) in people.indexed)
          AnimatedPositioned(
            key: ValueKey((person.number, person.name)),
            duration: Time.move,
            curve: Curves.easeOutBack,
            left: _edge,
            right: _edge,
            top: top + index * pitch,
            height: _captionTop + _captionHeight,
            child: Rise(
              animate: _arrived,
              by: 26,
              duration: _swell,
              delay: Duration(milliseconds: 60 * index),
              curve: Curves.easeOutBack,
              child: _Person(
                person: person,
                called: text('direct_link.person', {'number': person.number}),
                note: person.note == null ? '' : text.message(person.note!),
                said: _said[person.number] ??= _Said(),
              ),
            ),
          ),
        if (invites)
          AnimatedPositioned(
            key: const ValueKey('invite'),
            duration: Time.move,
            curve: Curves.easeOutBack,
            left: _edge - 12,
            top: top + people.length * pitch,
            height: _nameBox,
            child: Center(
              child: WordButton(
                label: text('direct_link.invite.title'),
                onTap: _invite,
                builder: (context, hover, down) => AnimatedScale(
                  duration: Time.hover,
                  curve: Curves.easeOut,
                  scale: down ? .97 : (hover ? 1.08 : 1),
                  child: const Glyph(Icons$.plus, size: 96),
                ),
              ),
            ),
          ),
        if (say.isNotEmpty)
          Positioned(
            left: _edge,
            right: _edge,
            bottom: 58,
            child: Rise(
              key: ValueKey(say),
              animate: _arrived,
              by: 31,
              duration: _swell,
              curve: Curves.easeOutBack,
              child: FitText(say, size: 44, lines: 2, color: tones.on),
            ),
          ),
        if (state?.canLeave ?? false)
          Positioned(
            right: 16,
            top: 14,
            child: WordButton(
              label: text('direct_link.leave'),
              onTap: () => unawaited(_run(const DirectLinkLeaveCommand())),
              builder: (context, hover, down) => Container(
                height: 32,
                padding: const EdgeInsets.symmetric(horizontal: 8),
                alignment: Alignment.center,
                child: Text(
                  text('direct_link.leave'),
                  strutStyle: const StrutStyle(
                    fontFamily: nanum,
                    fontSize: 20,
                    forceStrutHeight: true,
                  ),
                  style: flatStyle(context).copyWith(
                    fontSize: 20,
                    height: kTextHeightNone,
                    fontWeight: FontWeight.w500,
                    color: Ink.of(context),
                  ),
                ),
              ),
            ),
          ),
      ],
    );
  }
}

final class _Said {
  LinkSpeech? _last;
  final _turns = <String>{};

  bool has(LinkSpeech speech) {
    final last = _last;
    return last != null &&
        last.turn == speech.turn &&
        last.kind == speech.kind &&
        last.text == speech.text;
  }

  bool note(LinkSpeech speech) {
    _last = speech;
    return _turns.add(speech.turn);
  }
}

class _Person extends StatefulWidget {
  const _Person({
    required this.person,
    required this.called,
    required this.note,
    required this.said,
  });

  final LinkPerson person;
  final String called;
  final String note;
  final _Said said;

  @override
  State<_Person> createState() => _PersonState();
}

class _PersonState extends State<_Person> with TickerProviderStateMixin {
  static const _draw = Duration(milliseconds: 420);
  static const _fade = Duration(milliseconds: 600);
  static const _quiet = Duration(seconds: 2);
  static const _settle = Duration(milliseconds: 250);
  static const _keep = Duration(seconds: 5);

  late final AppModel _app = context.app;
  late final _base = AnimationController(
    vsync: this,
    duration: _draw,
    value: _linked ? 1 : 0,
  );
  late final _pen = AnimationController(vsync: this, duration: _draw);
  late final _ink = AnimationController(vsync: this, duration: _fade, value: 1);
  Timer? _quieting;
  Timer? _clearing;
  late Color _color = _speakerColor;
  LinkSpeech? _speech;
  bool _live = false;

  bool get _linked => widget.person.link != LinkPersonLink.none;
  bool get _direct => widget.person.link == LinkPersonLink.direct;
  Color get _speakerColor => switch (widget.person.paletteIndex) {
    null => const Color(0xffb4b4b4),
    final index => speakerColors[index],
  };

  @override
  void initState() {
    super.initState();
    _app.core.live.addListener(_heard);
  }

  @override
  void didUpdateWidget(_Person old) {
    super.didUpdateWidget(old);
    if (_linked) {
      _color = _speakerColor;
    }
    final linked = old.person.link != LinkPersonLink.none;
    if (_linked != linked) {
      _base.animateTo(_linked ? 1 : 0, curve: Curves.easeOutCubic);
    }
    if (!_direct) {
      _stop();
    }
  }

  @override
  void dispose() {
    _app.core.live.removeListener(_heard);
    _quieting?.cancel();
    _clearing?.cancel();
    _base.dispose();
    _pen.dispose();
    _ink.dispose();
    super.dispose();
  }

  void _heard() {
    final speech = _app.core.live.value?.directLink
        .where((item) => item.number == widget.person.number)
        .firstOrNull;
    if (speech == null || widget.said.has(speech)) {
      return;
    }
    final fresh = widget.said.note(speech);
    final translated = speech.kind == LinkSpeechKind.translation;
    if (!_direct ||
        speech.text.trim().isEmpty ||
        translated && !fresh && speech.turn != _speech?.turn) {
      return;
    }
    setState(() {
      if (_speech?.turn != speech.turn || !translated) {
        _speak();
      }
      _speech = speech;
    });
    _hold(translated ? _settle : _quiet, translated ? _keep : _quiet + _keep);
  }

  void _speak() {
    if (!_live) {
      _live = true;
      if (_ink.isCompleted) {
        _pen.forward(from: 0);
      }
      _ink.value = 0;
    }
  }

  void _hold(Duration quiet, Duration clear) {
    _quieting?.cancel();
    _clearing?.cancel();
    _quieting = Timer(quiet, () => setState(_hush));
    _clearing = Timer(clear, () {
      setState(() {
        _hush();
        _speech = null;
      });
    });
  }

  void _hush() {
    if (_live) {
      _live = false;
      _ink.forward(from: 0);
    }
  }

  void _stop() {
    _quieting?.cancel();
    _clearing?.cancel();
    _hush();
    _speech = null;
  }

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    final given = widget.person.name;
    final name = given ?? widget.called;
    final style = flatStyle(context, said: given ?? '');
    final size = lineSize(
      name,
      style,
      width: 720,
      size: 112,
      room: _width - 2 * _edge,
    );
    final color = _color;
    final wide = strokeUnder(size);
    final speech = _speech;
    return Stack(
      clipBehavior: Clip.none,
      children: [
        Positioned(
          left: 0,
          top: 0,
          height: _nameBox,
          child: Align(
            alignment: Alignment.bottomLeft,
            child: AnimatedScale(
              duration: const Duration(milliseconds: 230),
              curve: Curves.easeOutBack,
              alignment: const Alignment(-1, .4),
              scale: _live ? 1.03 : 1,
              child: TweenAnimationBuilder(
                duration: _swell,
                curve: Curves.easeOutBack,
                tween: Tween(end: _direct ? wide : underline),
                builder: (context, height, child) => TweenAnimationBuilder(
                  duration: _draw,
                  curve: Curves.easeOutCubic,
                  tween: ColorTween(
                    end: _direct ? color.withValues(alpha: .2) : color,
                  ),
                  builder: (context, tint, _) => CustomPaint(
                    painter: _NamePainter(
                      base: _base,
                      pen: _pen,
                      ink: _ink,
                      stroke: Stroke(color: tint!, height: height),
                      over: Stroke(
                        color: color.withValues(alpha: .38),
                        height: wide,
                      ),
                    ),
                    child: child,
                  ),
                ),
                child: Text(
                  name,
                  softWrap: false,
                  style: style.copyWith(
                    fontSize: size,
                    height: strokeHeight,
                    color: _linked
                        ? tones.on
                        : tones.label.withValues(alpha: .75),
                  ),
                ),
              ),
            ),
          ),
        ),
        Positioned(
          left: 0,
          right: 0,
          top: _captionTop,
          height: _captionHeight,
          child: _Caption(
            speech?.text.trim() ?? widget.note,
            said: speech != null,
            strong: speech?.kind == LinkSpeechKind.translation,
          ),
        ),
      ],
    );
  }
}

class _NamePainter extends CustomPainter {
  _NamePainter({
    required this.base,
    required this.pen,
    required this.ink,
    required this.stroke,
    required this.over,
  }) : super(repaint: Listenable.merge([base, pen, ink]));

  final Animation<double> base;
  final Animation<double> pen;
  final Animation<double> ink;
  final Stroke stroke;
  final Stroke over;

  @override
  void paint(Canvas canvas, Size size) {
    paintStroke(canvas, stroke.track(size), stroke.color, base.value);
    final left = 1 - Curves.easeOut.transform(ink.value);
    if (left > 0) {
      paintStroke(
        canvas,
        over.track(size),
        over.color.withValues(alpha: over.color.a * left),
        Curves.easeOutCubic.transform(pen.value),
      );
    }
  }

  @override
  bool shouldRepaint(_NamePainter old) => true;
}

class _Caption extends StatelessWidget {
  const _Caption(this.text, {required this.said, required this.strong});

  final String text;
  final bool said;
  final bool strong;

  static String _cut(String text, double most) {
    if (ems(text) <= most) {
      return text;
    }
    final chars = text.characters.toList();
    var start = chars.length;
    var room = most - ems('…');
    while (start > 0 && (room -= ems(chars[start - 1])) >= 0) {
      start--;
    }
    final space = chars.indexOf(' ', math.max(0, start - 1));
    return '…${chars.skip(space >= 0 && space < start + 12 ? space + 1 : start).join()}';
  }

  static String _latest(String text, TextStyle style, double width) {
    var most = _captionEms;
    var part = _cut(text, most);
    while (most > 1 && textWidth(part, style, _captionSize) > width) {
      part = _cut(text, most -= 1);
    }
    return part;
  }

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    final style = flatStyle(
      context,
      said: said ? text : '',
    ).copyWith(fontSize: _captionSize, color: strong ? tones.on : tones.label);
    return ClipRect(
      child: AnimatedSwitcher(
        duration: const Duration(milliseconds: 200),
        reverseDuration: const Duration(milliseconds: 150),
        switchInCurve: Curves.easeOutCubic,
        switchOutCurve: Curves.easeOut.flipped,
        layoutBuilder: (current, previous) =>
            Stack(fit: StackFit.expand, children: [...previous, ?current]),
        transitionBuilder: (child, animation) => AnimatedBuilder(
          animation: animation,
          child: child,
          builder: (context, child) {
            final leaving =
                animation.status == AnimationStatus.reverse ||
                animation.status == AnimationStatus.dismissed;
            return Opacity(
              opacity: animation.value.clamp(0, 1),
              child: FractionalTranslation(
                translation: Offset(
                  0,
                  (leaving ? -.35 : .35) * (1 - animation.value),
                ),
                child: child,
              ),
            );
          },
        ),
        child: Align(
          key: ValueKey(text),
          alignment: Alignment.centerLeft,
          child: text.isEmpty
              ? null
              : Text(
                  _latest(text, style, _width - 2 * _edge),
                  softWrap: false,
                  style: style,
                ),
        ),
      ),
    );
  }
}
