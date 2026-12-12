import 'dart:async';
import 'dart:math' as math;

import 'package:flet/flet.dart';
import 'package:flutter/scheduler.dart';
import 'package:flutter/widgets.dart';

const _entryMs = 105.0;
const _expiryMs = 140.0;

typedef _Turn = ({int token, double top, int? expiry});
typedef _Pose = ({double shift, double velocity});
const _rest = (shift: 0.0, velocity: 0.0);

double _smooth(double x) => x * x * (3 - 2 * x);

class CaptionColumnControl extends StatelessWidget {
  const CaptionColumnControl({super.key, required this.control});
  final Control control;

  @override
  Widget build(BuildContext context) {
    final turns =
        control.getList<_Turn>('turns', (item) {
          final values = item as List;
          return (
            token: values[0] as int,
            top: (values[1] as num).toDouble(),
            expiry: values[2] as int?,
          );
        }) ??
        const <_Turn>[];
    return LayoutControl(
      control: control,
      child: _CaptionViewport(
        epoch: control.getInt('reset_epoch', 0)!,
        size: Size(control.getDouble('width')!, control.getDouble('height')!),
        gap: control.getDouble('spacing', 10)!,
        turns: turns,
        cards: [
          for (final child in control.children('controls'))
            RepaintBoundary(child: ControlWidget(control: child)),
        ],
      ),
    );
  }
}

class _Glide {
  _Glide(this.start, this.from, double speed, double pitch) {
    brake = from * speed > 0 ? math.min(40.0, .2 * pitch / speed.abs()) : 0;
    final distance = from + speed * brake * .5;
    duration = (distance.abs() / pitch * 130).clamp(130.0, 210.0);
    velocity = brake == 0
        ? speed.sign * math.min(speed.abs(), 3 * from.abs() / duration)
        : speed;
  }

  final double start;
  final double from;
  late final double velocity;
  late final double brake;
  late final double duration;

  double get end => start + brake + duration;

  _Pose sample(double now) {
    final t = now - start;
    if (t < brake) {
      final x = t / brake;
      return (
        shift: from + velocity * t * (1 - .5 * x),
        velocity: velocity * (1 - x),
      );
    }
    final distance = from + velocity * brake * .5;
    final v = brake > 0 ? 0.0 : velocity;
    final x = (t - brake) / duration;
    final r = 1 - x;
    return (
      shift: r * r * (distance * (1 + 2 * x) + v * duration * x),
      velocity: r * (v * (1 - 3 * x) - 6 * distance * x / duration),
    );
  }
}

class _CaptionViewport extends StatefulWidget {
  const _CaptionViewport({
    required this.epoch,
    required this.size,
    required this.gap,
    required this.turns,
    required this.cards,
  });

  final int epoch;
  final Size size;
  final double gap;
  final List<_Turn> turns;
  final List<Widget> cards;

  double get pitch => (size.height + gap) / 2;
  double get cardHeight => size.height - pitch;

  @override
  State<_CaptionViewport> createState() => _CaptionViewportState();
}

class _CaptionViewportState extends State<_CaptionViewport>
    with SingleTickerProviderStateMixin {
  late final _ticker = createTicker((_) => setState(() {}));
  Timer? _wake;
  _Glide? _glide;
  _Pose _pose = _rest;
  double _published = 0;
  final _entries = <int, double?>{};
  final _deadlines = <int, double>{};

  double get _now =>
      SchedulerBinding.instance.currentFrameTimeStamp.inMicroseconds / 1000;

  @override
  void initState() {
    super.initState();
    _setDeadlines();
  }

  void _setDeadlines() {
    _deadlines.clear();
    for (final turn in widget.turns) {
      if (turn.expiry case final expiry?) {
        _deadlines[turn.token] =
            _now + (expiry - DateTime.now().millisecondsSinceEpoch);
      }
    }
  }

  @override
  void didUpdateWidget(_CaptionViewport oldWidget) {
    super.didUpdateWidget(oldWidget);
    _setDeadlines();
    final old = oldWidget.turns;
    final next = widget.turns;
    if (oldWidget.epoch != widget.epoch ||
        oldWidget.size != widget.size ||
        oldWidget.gap != widget.gap ||
        old.isEmpty ||
        next.isEmpty) {
      _entries.clear();
      _glide = null;
      return;
    }
    _entries.removeWhere((token, _) => !next.any((t) => t.token == token));
    var survivor = false;
    for (final turn in next) {
      final index = old.indexWhere((t) => t.token == turn.token);
      if (index < 0) {
        _entries[turn.token] = null;
      } else if (!survivor) {
        survivor = true;
        if (old[index].top != turn.top) _retarget(old[index].top, turn.top);
      }
    }
    if (!survivor) _glide = null;
  }

  void _retarget(double oldTop, double top) {
    final pitch = widget.pitch;
    final distance = _pose.shift + oldTop - top;
    final edge = distance.clamp(
      -top - widget.cardHeight,
      widget.size.height - top,
    );
    final hidden = distance - edge;
    final lead = math.min(2 * hidden.abs(), math.min(.5 * pitch, edge.abs()));
    final from = edge - hidden.sign * lead;
    if (from == 0) {
      _glide = null;
      return;
    }
    _glide = _Glide(
      _glide != null ? _published : _now,
      from,
      _pose.velocity,
      pitch,
    );
  }

  @override
  void dispose() {
    _wake?.cancel();
    _ticker.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final now = _published = _now;
    var wakeAt = double.infinity;
    if (_glide case final glide? when now >= glide.end) {
      _glide = null;
    }
    var moving = _glide != null;
    _pose = _glide?.sample(now) ?? _rest;
    final cards = <Widget>[];
    for (var i = 0; i < widget.turns.length; i++) {
      final turn = widget.turns[i];
      final top = turn.top + _pose.shift;
      var opacity = 1.0;
      if (_entries.containsKey(turn.token)) {
        if (top < widget.size.height && top + widget.cardHeight > 0) {
          _entries[turn.token] ??= now;
        }
        final age = now - (_entries[turn.token] ?? now);
        if (age >= _entryMs) {
          _entries.remove(turn.token);
        } else {
          opacity = .2 + .8 * _smooth(age / _entryMs);
          moving = true;
        }
      }
      if (_deadlines[turn.token] case final end?) {
        final remaining = end - now;
        if (remaining > _expiryMs) {
          wakeAt = math.min(wakeAt, end - _expiryMs);
        } else if (remaining > 0) {
          opacity *= _smooth(remaining / _expiryMs);
          moving = true;
        } else {
          opacity = 0;
        }
      }
      cards.add(
        Positioned(
          key: ValueKey(turn.token),
          top: turn.top,
          left: 0,
          right: 0,
          height: widget.cardHeight,
          child: Opacity(opacity: opacity, child: widget.cards[i]),
        ),
      );
    }
    _wake?.cancel();
    _wake = null;
    if (moving) {
      if (!_ticker.isActive) _ticker.start();
    } else {
      if (_ticker.isActive) _ticker.stop();
      if (wakeAt.isFinite) {
        _wake = Timer(
          Duration(milliseconds: (wakeAt - now).ceil()),
          () => setState(() {}),
        );
      }
    }
    return ClipRect(
      child: Transform.translate(
        offset: Offset(0, _pose.shift),
        child: Stack(clipBehavior: Clip.none, children: cards),
      ),
    );
  }
}
