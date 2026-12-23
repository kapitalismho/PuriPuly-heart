import 'dart:math' as math;

import 'package:flutter/widgets.dart';

import 'covered.dart';
import 'icons.dart';
import 'tokens.dart';

final _trigger = svgPath(
  'M-17 8C-17 -3 17 -3 17 8C17 22 20 38 25 53C28 65 17 69 0 69'
  'C-17 69 -28 65 -25 53C-20 38 -17 22 -17 8Z',
);
final _handle = svgPath(
  'M0 -88C36 -88 57 -69 57 -42C57 -20 42 -10 37 8L31 66C29 84 17 92 0 92'
  'C-17 92 -29 84 -31 66L-37 8C-42 -10 -57 -20 -57 -42C-57 -69 -36 -88 0 -88Z',
);
final _shoulders = svgPath(
  'M-36 70V126C-36 152 -62 160 -112 170C-176 184 -204 226 -204 296'
  'Q-204 340 -160 340H160Q204 340 204 296C204 226 176 184 112 170'
  'C62 160 36 152 36 126V70Z',
);
final _head = svgPath(
  'M0 -118C46 -118 84 -80 84 -34V14C84 60 46 98 0 98C-46 98 -84 60 -84 14V-34'
  'C-84 -80 -46 -118 0 -118Z',
);
final _headset = svgPath(
  'M-68 -60H68Q100 -60 100 -30V4Q100 36 68 36H42Q29 36 20 24Q0 0 -20 24'
  'Q-29 36 -42 36H-68Q-100 36 -100 4V-30Q-100 -60 -68 -60Z',
);
final _grip = RRect.fromRectAndRadius(
  const Rect.fromLTWH(-61, -5, 50, 38),
  const Radius.circular(16),
);

const _padSize = Size(132, 192);
const handAt = Offset(-184, -4);
const _handLowered = Offset(-78, 326);
const _handScale = .86;

final class GestureInk {
  const GestureInk({
    required this.ground,
    required this.control,
    required this.body,
    required this.button,
    required this.well,
    required this.pressed,
  });

  GestureInk.onSurface(Tones tones)
    : ground = tones.surface,
      control = tones.primary,
      body = tones.primary.withValues(alpha: .32),
      button = tones.primary.withValues(alpha: .36),
      well = const Color(0x4d000000),
      pressed = tones.on;

  GestureInk.onPrimary(Tones tones)
    : ground = tones.primary,
      control = tones.onPrimary,
      body = tones.onPrimary,
      button = tones.onPrimary.withValues(alpha: .62),
      well = const Color(0x38000000),
      pressed = tones.on;

  final Color ground;
  final Color control;
  final Color body;
  final Color button;
  final Color well;
  final Color pressed;
}

double during(
  double now,
  double start,
  double length, [
  Curve curve = Curves.linear,
]) => curve.transform(((now - start) / length).clamp(0.0, 1.0));

final class PadPose {
  const PadPose({this.trigger = 0, this.grip = 0, this.shake = 0});

  const PadPose.rest() : this();

  factory PadPose.at(
    double now, {
    required double pull,
    required double squeeze,
    required double letGo,
    required double relax,
    double shake = 0,
  }) => PadPose(
    trigger: _held(now, pull, letGo),
    grip: _held(now, squeeze, relax),
    shake: shake,
  );

  static double _held(double now, double down, double up) => now < up
      ? during(now, down, .17, Curves.easeOut)
      : 1 - during(now, up, .21, Curves.easeOutBack);

  static PadPose lerp(PadPose a, double t) =>
      PadPose(trigger: a.trigger * (1 - t), grip: a.grip * (1 - t));

  final double trigger;
  final double grip;
  final double shake;
}

double shakeAt(double now) {
  const steps = [0.0, 1.0, -.75, .5, -.25, 0.0];
  final at = now / .056;
  if (at <= 0 || at >= steps.length - 1) {
    return 0;
  }
  final step = at.floor();
  return steps[step] +
      (steps[step + 1] - steps[step]) * Curves.easeInOut.transform(at - step);
}

void paintPad(
  Canvas canvas,
  Offset center,
  double scale,
  GestureInk ink,
  PadPose pose, {
  bool right = false,
}) {
  final fill = Paint();
  final trigger = pose.trigger.clamp(0.0, 1.0);
  final grip = pose.grip.clamp(0.0, 1.0);
  canvas
    ..save()
    ..translate(center.dx + pose.shake * _padSize.width * scale, center.dy)
    ..scale(right ? -scale : scale, scale)
    ..scale(1 - .05 * pose.grip);
  final slab = _grip.shift(Offset(11 * pose.grip, 0));
  canvas
    ..drawRRect(slab, fill..color = ink.ground)
    ..drawRRect(slab, fill..color = ink.button);
  if (grip > 0) {
    canvas.drawRRect(
      slab,
      fill..color = ink.pressed.withValues(alpha: ink.pressed.a * grip),
    );
  }
  canvas
    ..drawPath(
      _handle,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 9
        ..strokeCap = StrokeCap.round
        ..strokeJoin = StrokeJoin.round
        ..color = ink.ground,
    )
    ..drawPath(_handle, fill..color = ink.control)
    ..translate(0, -66)
    ..scale(.74)
    ..save()
    ..translate(0, 8 * (1 - pose.trigger))
    ..drawPath(_trigger, fill..color = ink.control)
    ..drawPath(_trigger, fill..color = ink.well)
    ..restore()
    ..scale(1 - .24 * pose.trigger)
    ..drawPath(_trigger, fill..color = ink.ground)
    ..drawPath(_trigger, fill..color = ink.button);
  if (trigger > 0) {
    canvas.drawPath(
      _trigger,
      fill..color = ink.pressed.withValues(alpha: ink.pressed.a * trigger),
    );
  }
  canvas.restore();
}

final class PersonPose {
  const PersonPose({
    this.raised = 1,
    this.hand = 1,
    this.nod = 0,
    this.pad = const PadPose.rest(),
  });

  final double raised;
  final double hand;
  final double nod;
  final PadPose pad;
}

void paintPerson(
  Canvas canvas,
  Offset center,
  double scale,
  GestureInk ink,
  PersonPose pose, {
  bool right = false,
}) {
  final fill = Paint();
  canvas
    ..save()
    ..translate(center.dx, center.dy)
    ..scale(right ? -scale : scale, scale)
    ..drawPath(_shoulders, fill..color = ink.body)
    ..save()
    ..translate(0, -6 * pose.nod)
    ..drawPath(_head, fill..color = ink.ground)
    ..drawPath(_head, fill..color = ink.body)
    ..drawPath(_headset, fill..color = ink.pressed)
    ..restore();
  final hand = pose.hand.clamp(0.0, 1.0);
  if (hand > 0) {
    if (hand < 1) {
      canvas.saveLayer(null, Paint()..color = Color.fromRGBO(0, 0, 0, hand));
    }
    paintPad(
      canvas,
      handAt + _handLowered * (1 - pose.raised),
      _handScale,
      ink,
      pose.pad,
    );
    if (hand < 1) {
      canvas.restore();
    }
  }
  canvas.restore();
}

void paintRings(
  Canvas canvas,
  Offset center,
  double radius,
  Color color,
  double since, {
  required int level,
  double? reach,
  double width = 11,
}) {
  final end = reach ?? .95 + level / 3 * .55;
  final stroke = Paint()..style = PaintingStyle.stroke;
  for (var index = 0; index < level; index++) {
    final now = since - index * .17 - .03;
    if (now <= 0 || now >= 1.23) {
      continue;
    }
    final scale = .7 + (end - .7) * during(now, 0, 1.23, Curves.easeOutCubic);
    final shown =
        .75 *
        during(now, 0, .22, Curves.easeOut) *
        (1 - during(now, .23, 1, Curves.easeOut));
    canvas.drawCircle(
      center,
      radius * scale,
      stroke
        ..strokeWidth = width * scale
        ..color = color.withValues(alpha: color.a * shown),
    );
  }
}

const holdCycle = Duration(milliseconds: 2800);

class HoldPainter extends CustomPainter {
  HoldPainter({
    required this.clock,
    required this.ink,
    required this.center,
    required this.scale,
    required this.ringRadius,
    this.ringWidth = 11,
    this.level = 2,
    this.reach,
    this.haptics = false,
    this.right = false,
    this.pop,
    this.buzz,
  }) : super(repaint: Listenable.merge([clock, pop, buzz]));

  final Animation<double> clock;
  final GestureInk ink;
  final Offset center;
  final double scale;
  final double ringRadius;
  final double ringWidth;
  final int level;
  final double? reach;
  final bool haptics;
  final bool right;
  final Animation<double>? pop;
  final Animation<double>? buzz;

  @override
  void paint(Canvas canvas, Size size) {
    final now = clock.value * 2.8;
    final buzz = this.buzz;
    final shaken = buzz != null && buzz.isAnimating
        ? shakeAt(buzz.value * .28)
        : haptics
        ? shakeAt(now - .84)
        : 0.0;
    paintRings(
      canvas,
      center,
      ringRadius,
      ink.control,
      now - .84,
      level: level,
      reach: reach,
      width: ringWidth,
    );
    final pop = this.pop;
    final grown = pop == null
        ? 1.0
        : .84 + .16 * Curves.easeOutBack.transform(pop.value);
    paintPad(
      canvas,
      center,
      scale * grown,
      ink,
      PadPose.at(
        now,
        pull: .45,
        squeeze: .65,
        letGo: 2.4,
        relax: 2.55,
        shake: shaken * .05,
      ),
      right: right,
    );
  }

  @override
  bool shouldRepaint(HoldPainter old) =>
      old.ink.ground != ink.ground ||
      old.center != center ||
      old.level != level ||
      old.haptics != haptics ||
      old.right != right;
}

class VoiceBars extends StatefulWidget {
  const VoiceBars({
    super.key,
    required this.unit,
    required this.color,
    this.gap = 2,
    this.shape = const [6, 12, 20, 12, 6],
    this.levels = const [1, .72, .4, .62],
    this.resting = false,
  });

  final double unit;
  final Color color;
  final double gap;
  final List<double> shape;
  final List<double> levels;
  final bool resting;

  @override
  State<VoiceBars> createState() => _VoiceBarsState();
}

class _VoiceBarsState extends State<VoiceBars> with TickerProviderStateMixin {
  late final _clock = EndlessMotion(
    vsync: this,
    duration: Duration(milliseconds: 310 * widget.levels.length),
  );
  late final _calm = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 310),
    value: widget.resting ? 1 : 0,
  );

  @override
  void initState() {
    super.initState();
    if (!widget.resting) {
      _clock.play();
    }
  }

  @override
  void didUpdateWidget(VoiceBars old) {
    super.didUpdateWidget(old);
    if (widget.resting != old.resting) {
      if (widget.resting) {
        _clock.rest();
        _calm.forward();
      } else {
        _calm.reverse();
        _clock.play();
      }
    }
  }

  @override
  void dispose() {
    _clock.dispose();
    _calm.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final bar = 2 * widget.unit;
    final gap = widget.gap * widget.unit;
    final count = widget.shape.length;
    return CustomPaint(
      size: Size(
        bar * count + gap * (count - 1),
        widget.shape.reduce(math.max) * widget.unit,
      ),
      painter: _BarsPainter(
        clock: _clock,
        calm: _calm,
        color: widget.color,
        heights: [for (final height in widget.shape) height * widget.unit],
        levels: widget.levels,
        bar: bar,
        gap: gap,
      ),
    );
  }
}

class _BarsPainter extends CustomPainter {
  _BarsPainter({
    required this.clock,
    required this.calm,
    required this.color,
    required this.heights,
    required this.levels,
    required this.bar,
    required this.gap,
  }) : super(repaint: Listenable.merge([clock, calm]));

  final Animation<double> clock;
  final Animation<double> calm;
  final Color color;
  final List<double> heights;
  final List<double> levels;
  final double bar;
  final double gap;

  @override
  void paint(Canvas canvas, Size size) {
    final at = clock.value * levels.length;
    final step = at.floor() % levels.length;
    final t = Curves.easeInOut.transform(at - at.floor());
    final calmed = Curves.easeInOut.transform(calm.value);
    final paint = Paint()..color = color;
    for (var index = 0; index < heights.length; index++) {
      double level(int step) => levels[(step + index * 3) % levels.length];
      final moving =
          heights[index] * (level(step) + (level(step + 1) - level(step)) * t);
      final height = moving + (bar - moving) * calmed;
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromLTWH(
            index * (bar + gap),
            (size.height - height) / 2,
            bar,
            height,
          ),
          Radius.circular(bar / 2),
        ),
        paint,
      );
    }
  }

  @override
  bool shouldRepaint(_BarsPainter old) => old.color != color;
}

class ChatOff extends StatelessWidget {
  const ChatOff({super.key, required this.size, required this.color});

  final double size;
  final Color color;

  @override
  Widget build(BuildContext context) =>
      CustomPaint(size: Size.square(size), painter: _ChatOffPainter(color));
}

class _ChatOffPainter extends CustomPainter {
  const _ChatOffPainter(this.color);

  final Color color;
  static final _lines = svgPath('M4 5H20V16H8L4 20ZM3 3L21 21');

  @override
  void paint(Canvas canvas, Size size) {
    canvas
      ..save()
      ..scale(size.width / 24)
      ..drawPath(
        _lines,
        Paint()
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2
          ..strokeCap = StrokeCap.round
          ..strokeJoin = StrokeJoin.round
          ..color = color,
      )
      ..restore();
  }

  @override
  bool shouldRepaint(_ChatOffPainter old) => old.color != color;
}
