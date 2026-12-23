import 'dart:math' as math;

import 'package:flutter/widgets.dart';

import '../ui/tokens.dart';

abstract final class Ease {
  static const linear = Curves.linear;
  static const cubic = Curve$.cubic;
  static const back = Curve$.back;
  static const out = Curve$.out;
  static const glide = Cubic(.645, .045, .355, 1);
  static const into = Cubic(.42, 0, 1, 1);
  static const soft = Cubic(.42, 0, .58, 1);
  static const rise = Cubic(.25, .46, .45, .94);
}

final class _Key<T> {
  const _Key(this.time, this.value, this.curve);

  final double time;
  final T value;
  final Curve curve;
}

final class _Track<T> {
  _Track(T start) : _keys = [_Key(0, start, Ease.linear)];

  final List<_Key<T>> _keys;

  void start(T value) => _keys[0] = _Key(0, value, Ease.linear);

  void add(double time, double duration, T value, Curve curve) {
    final last = _keys.last;
    if (time > last.time) {
      _keys.add(_Key(time, last.value, Ease.linear));
    }
    _keys.add(_Key(math.max(time, last.time) + duration, value, curve));
  }

  T at(double time, T Function(T from, T to, double share) mix) {
    var index = _keys.length - 1;
    while (index > 0 && _keys[index].time > time) {
      index--;
    }
    final key = _keys[index];
    if (index == _keys.length - 1) {
      return key.value;
    }
    final next = _keys[index + 1];
    return mix(
      key.value,
      next.value,
      next.curve.transform(
        ((time - key.time) / (next.time - key.time)).clamp(0.0, 1.0),
      ),
    );
  }
}

double _number(double from, double to, double share) =>
    from + (to - from) * share;

Color _color(Color from, Color to, double share) =>
    Color.lerp(from, to, share)!;

enum Measure {
  left,
  top,
  width,
  height,
  radius,
  depth,
  dx,
  dy,
  sx,
  sy,
  turn,
  opacity,
}

enum Tint { fill, ink, edge, rim }

typedef Draw = void Function(Canvas canvas, Size size, Color ink);

final class Node {
  Node(
    Rect box, {
    double radius = 0,
    double depth = 0,
    Color? fill,
    Color? ink,
    Color? edge,
    this.spread = 0,
    this.origin = const Offset(.5, .5),
    this.clip = false,
    this.fills = false,
    this.draw,
  }) : _measures = [
         box.left,
         box.top,
         box.width,
         box.height,
         radius,
         depth,
         0,
         0,
         1,
         1,
         0,
         1,
       ],
       _tints = [fill, ink, edge, null];

  Node.filling({this.clip = false, this.draw})
    : spread = 0,
      origin = const Offset(.5, .5),
      fills = true,
      _measures = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1],
      _tints = [null, null, null, null];

  final double spread;
  final Offset origin;
  final bool clip;
  final bool fills;
  final Draw? draw;
  bool hidden = false;
  final children = <Node>[];
  final List<double> _measures;
  final List<Color?> _tints;
  final _moves = List<_Track<double>?>.filled(Measure.values.length, null);
  final _fades = List<_Track<Color>?>.filled(Tint.values.length, null);

  Node add(Node child) {
    children.add(child);
    return child;
  }

  Rect get box => Rect.fromLTWH(
    _measures[Measure.left.index],
    _measures[Measure.top.index],
    _measures[Measure.width.index],
    _measures[Measure.height.index],
  );

  double measure(Measure measure, double time) =>
      _moves[measure.index]?.at(time, _number) ?? _measures[measure.index];

  Color? tint(Tint tint, double time) =>
      _fades[tint.index]?.at(time, _color) ?? _tints[tint.index];

  void _start(Measure measure, double value) {
    _measures[measure.index] = value;
    _moves[measure.index]?.start(value);
  }

  void _move(
    Measure measure,
    double time,
    double duration,
    double value,
    Curve curve,
  ) => (_moves[measure.index] ??= _Track(
    _measures[measure.index],
  )).add(time, duration, value, curve);

  void _tint(
    Tint tint,
    double time,
    double duration,
    Color value,
    Curve curve,
  ) => (_fades[tint.index] ??= _Track(
    _tints[tint.index] ?? value.withValues(alpha: 0),
  )).add(time, duration, value, curve);

  void paint(
    Canvas canvas,
    double time,
    Color ink, [
    Size parent = Size.zero,
    double parentRadius = 0,
  ]) {
    var alpha = measure(Measure.opacity, time);
    final sx = measure(Measure.sx, time);
    final sy = measure(Measure.sy, time);
    if (hidden || alpha <= 0 || sx == 0 || sy == 0) {
      return;
    }
    final size = fills
        ? parent
        : Size(
            math.max(0, measure(Measure.width, time)),
            math.max(0, measure(Measure.height, time)),
          );
    final radius = fills ? parentRadius : measure(Measure.radius, time);
    final turn = measure(Measure.turn, time);
    canvas
      ..save()
      ..translate(
        measure(Measure.left, time) + measure(Measure.dx, time),
        measure(Measure.top, time) + measure(Measure.dy, time),
      );
    if (sx != 1 || sy != 1 || turn != 0) {
      final x = size.width * origin.dx;
      final y = size.height * origin.dy;
      canvas
        ..translate(x, y)
        ..rotate(turn)
        ..scale(sx, sy)
        ..translate(-x, -y);
    }
    final own = tint(Tint.ink, time) ?? ink;
    final fill = tint(Tint.fill, time);
    final edge = tint(Tint.edge, time);
    final layered =
        alpha < 1 && (children.isNotEmpty || (draw != null && fill != null));
    if (layered) {
      canvas.saveLayer(null, Paint()..color = Color.fromRGBO(0, 0, 0, alpha));
      alpha = 1;
    }
    final shape = RRect.fromRectAndRadius(
      Offset.zero & size,
      Radius.circular(math.min(math.max(0, radius), size.shortestSide / 2)),
    );
    final depth = measure(Measure.depth, time);
    if (edge != null && (depth != 0 || spread != 0)) {
      canvas.drawRRect(
        shape.inflate(spread).shift(Offset(0, depth)),
        Paint()..color = _faded(edge, alpha),
      );
    }
    final rim = tint(Tint.rim, time);
    if (rim != null && rim.a > 0) {
      canvas.drawRRect(
        shape.inflate(4),
        Paint()
          ..style = PaintingStyle.stroke
          ..strokeWidth = 8
          ..color = _faded(rim, alpha),
      );
    }
    if (fill != null && fill.a > 0) {
      canvas.drawRRect(shape, Paint()..color = _faded(fill, alpha));
    }
    if (clip) {
      canvas.clipRRect(shape);
    }
    draw?.call(canvas, size, _faded(own, alpha));
    for (final child in children) {
      child.paint(canvas, time, own, size, radius);
    }
    if (layered) {
      canvas.restore();
    }
    canvas.restore();
  }
}

Color _faded(Color color, double alpha) =>
    alpha >= 1 ? color : color.withValues(alpha: color.a * alpha);

base class Timeline {
  double origin = 0;
  double end = 0;

  Node at(
    Node node, {
    double? opacity,
    double? dx,
    double? dy,
    double? scale,
    double? sx,
    double? sy,
    double? turn,
    double? depth,
  }) {
    for (final (measure, value) in [
      (Measure.opacity, opacity),
      (Measure.dx, dx),
      (Measure.dy, dy),
      (Measure.sx, sx ?? scale),
      (Measure.sy, sy ?? scale),
      (Measure.turn, turn),
      (Measure.depth, depth),
    ]) {
      if (value != null) {
        node._start(measure, value);
      }
    }
    return node;
  }

  Node to(
    Node node,
    double time,
    double duration, {
    Rect? box,
    double? radius,
    double? depth,
    double? opacity,
    double? dx,
    double? dy,
    double? scale,
    double? sx,
    double? sy,
    double? turn,
    Color? fill,
    Color? ink,
    Color? edge,
    Color? rim,
    Curve ease = Ease.cubic,
  }) {
    final start = time + origin;
    for (final (measure, value) in [
      (Measure.left, box?.left),
      (Measure.top, box?.top),
      (Measure.width, box?.width),
      (Measure.height, box?.height),
      (Measure.radius, radius),
      (Measure.depth, depth),
      (Measure.opacity, opacity),
      (Measure.dx, dx),
      (Measure.dy, dy),
      (Measure.sx, sx ?? scale),
      (Measure.sy, sy ?? scale),
      (Measure.turn, turn),
    ]) {
      if (value != null) {
        node._move(measure, start, duration, value, ease);
      }
    }
    for (final (tint, value) in [
      (Tint.fill, fill),
      (Tint.ink, ink),
      (Tint.edge, edge),
      (Tint.rim, rim),
    ]) {
      if (value != null) {
        node._tint(tint, start, duration, value, ease);
      }
    }
    end = math.max(end, start + duration);
    return node;
  }

  Node show(double time, Node node) {
    at(node, opacity: 0);
    return to(node, time, 0, opacity: 1);
  }

  void off(double time, Iterable<Node> nodes) {
    for (final node in nodes) {
      to(node, time, 0, opacity: 0);
    }
  }

  Node rise(Node node, double time, [double by = 60, double duration = 380]) {
    at(node, opacity: 0, dy: by);
    to(node, time, math.min(160, duration), opacity: 1, ease: Ease.out);
    return to(node, time, duration, dy: 0, ease: Ease.back);
  }

  Node grow(Node node, double time, [double duration = 380]) {
    at(node, scale: 0);
    return to(node, time, duration, scale: 1, ease: Ease.back);
  }

  void leave(double time, double by, Node node) =>
      to(node, time, 200, opacity: 0, dy: by, ease: Ease.into);
}
