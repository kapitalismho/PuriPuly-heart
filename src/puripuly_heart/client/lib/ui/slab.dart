import 'package:flutter/rendering.dart';
import 'package:flutter/widgets.dart';

import 'press.dart';
import 'tokens.dart';

class Ink extends InheritedWidget {
  const Ink({super.key, required this.color, required super.child});

  final Color color;

  static Color of(BuildContext context) =>
      context.dependOnInheritedWidgetOfExactType<Ink>()!.color;

  @override
  bool updateShouldNotify(Ink oldWidget) => color != oldWidget.color;
}

final class SlabLook {
  const SlabLook({
    required this.lift,
    required this.depth,
    required this.face,
    required this.edge,
    required this.ink,
  });

  final double lift;
  final double depth;
  final Color face;
  final Color edge;
  final Color ink;

  static SlabLook lerp(SlabLook a, SlabLook b, double t) => SlabLook(
    lift: a.lift + (b.lift - a.lift) * t,
    depth: a.depth + (b.depth - a.depth) * t,
    face: Color.lerp(a.face, b.face, t)!,
    edge: Color.lerp(a.edge, b.edge, t)!,
    ink: Color.lerp(a.ink, b.ink, t)!,
  );

  @override
  bool operator ==(Object other) =>
      other is SlabLook &&
      other.lift == lift &&
      other.depth == depth &&
      other.face == face &&
      other.edge == edge &&
      other.ink == ink;

  @override
  int get hashCode => Object.hash(lift, depth, face, edge, ink);
}

final class SlabKind {
  const SlabKind({
    required this.depth,
    required this.radius,
    required this.face,
    required this.edge,
    required this.ink,
    this.hoverInk,
    this.onFace,
    this.onEdge,
    this.onInk,
    this.sink = .66,
    this.hoverSink,
    this.hoverLift = 1,
  });

  final double depth;
  final double radius;
  final Color face;
  final Color edge;
  final Color ink;
  final Color? hoverInk;
  final Color? onFace;
  final Color? onEdge;
  final Color? onInk;
  final double sink;
  final double? hoverSink;
  final double hoverLift;

  SlabLook look({required bool on, required bool hover, required bool down}) {
    final top = on ? onFace ?? face : face;
    final side = on ? onEdge ?? edge : edge;
    final text = on ? onInk ?? ink : (hover ? hoverInk ?? ink : ink);
    if (down) {
      return SlabLook(lift: depth, depth: 0, face: top, edge: side, ink: text);
    }
    if (on) {
      final sunk = depth * (hover ? hoverSink ?? sink : sink);
      return SlabLook(
        lift: sunk,
        depth: depth - sunk,
        face: top,
        edge: side,
        ink: text,
      );
    }
    return SlabLook(
      lift: hover ? -hoverLift : 0,
      depth: hover ? depth + hoverLift : depth,
      face: top,
      edge: side,
      ink: text,
    );
  }
}

class Slab extends StatelessWidget {
  const Slab({
    super.key,
    required this.kind,
    required this.child,
    this.on = false,
    this.onTap,
    this.onSecondaryTap,
    this.width,
    this.height,
    this.label,
    this.radius,
    this.held = false,
    this.overlay,
  });

  final SlabKind kind;
  final Widget child;
  final bool on;
  final VoidCallback? onTap;
  final VoidCallback? onSecondaryTap;
  final double? width;
  final double? height;
  final String? label;
  final BorderRadius? radius;
  final bool held;
  final Widget Function(BuildContext context, bool hover)? overlay;

  @override
  Widget build(BuildContext context) => SizedBox(
    width: width,
    height: height,
    child: Pressable(
      onTap: onTap,
      onSecondaryTap: onSecondaryTap,
      radius: kind.radius,
      face: on ? kind.onFace ?? kind.face : kind.face,
      selected: on ? true : null,
      label: label,
      builder: (context, hover, down) => SlabSurface(
        look: kind.look(
          on: on,
          hover: hover && onTap != null,
          down: (down && onTap != null) || held,
        ),
        radius: radius ?? BorderRadius.circular(kind.radius),
        child: switch (overlay) {
          null => child,
          final overlay => Stack(
            fit: StackFit.expand,
            clipBehavior: Clip.none,
            children: [child, overlay(context, hover)],
          ),
        },
      ),
    ),
  );
}

class SlabSurface extends StatefulWidget {
  const SlabSurface({
    super.key,
    required this.look,
    required this.radius,
    required this.child,
  });

  final SlabLook look;
  final BorderRadius radius;
  final Widget child;

  @override
  State<SlabSurface> createState() => _SlabSurfaceState();
}

class _SlabSurfaceState extends State<SlabSurface>
    with SingleTickerProviderStateMixin {
  late final _motion = AnimationController(vsync: this, duration: Time.press);
  late SlabLook _from = widget.look;
  late SlabLook _to = widget.look;

  SlabLook get _now => _motion.isAnimating
      ? SlabLook.lerp(_from, _to, Curve$.out.transform(_motion.value))
      : _to;

  @override
  void didUpdateWidget(SlabSurface old) {
    super.didUpdateWidget(old);
    if (widget.look != _to) {
      _from = _now;
      _to = widget.look;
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
      final look = _now;
      return _SlabPaint(
        look: look,
        radius: widget.radius,
        child: Ink(color: look.ink, child: child!),
      );
    },
  );
}

class _SlabPaint extends SingleChildRenderObjectWidget {
  const _SlabPaint({required this.look, required this.radius, super.child});

  final SlabLook look;
  final BorderRadius radius;

  @override
  RenderObject createRenderObject(BuildContext context) =>
      _RenderSlab(look, radius);

  @override
  void updateRenderObject(BuildContext context, _RenderSlab renderObject) {
    renderObject
      ..look = look
      ..radius = radius;
  }
}

class _RenderSlab extends RenderProxyBox {
  _RenderSlab(this._look, this._radius);

  SlabLook _look;
  set look(SlabLook value) {
    if (value != _look) {
      _look = value;
      markNeedsPaint();
    }
  }

  BorderRadius _radius;
  set radius(BorderRadius value) {
    if (value != _radius) {
      _radius = value;
      markNeedsPaint();
    }
  }

  static final _paint = Paint();

  @override
  void paint(PaintingContext context, Offset offset) {
    final shape = _radius.toRRect(offset & size);
    if (_look.depth > .01) {
      context.canvas.drawRRect(
        shape.shift(Offset(0, _look.lift + _look.depth)),
        _paint..color = _look.edge,
      );
    }
    if (_look.face.a > 0) {
      context.canvas.drawRRect(
        shape.shift(Offset(0, _look.lift)),
        _paint..color = _look.face,
      );
    }
    super.paint(context, offset.translate(0, _look.lift));
  }

  @override
  void applyPaintTransform(RenderBox child, Matrix4 transform) {
    transform.translateByDouble(0, _look.lift, 0, 1);
  }
}
