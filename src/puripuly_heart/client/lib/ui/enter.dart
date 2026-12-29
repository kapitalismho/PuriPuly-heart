import 'dart:math' as math;

import 'package:flutter/rendering.dart';
import 'package:flutter/widgets.dart';

import 'press.dart';
import 'tokens.dart';

enum EnterKind { key, item, line, panel }

class EnterScope extends StatefulWidget {
  const EnterScope({
    super.key,
    required this.child,
    this.hold = Duration.zero,
    this.animate = true,
    this.fromPress = true,
  });

  final Widget child;
  final Duration hold;
  final bool animate;
  final bool fromPress;

  @override
  State<EnterScope> createState() => _EnterScopeState();
}

class _EnterScopeState extends State<EnterScope>
    with SingleTickerProviderStateMixin {
  late final _clock = AnimationController.unbounded(vsync: this);
  final _counts = List.filled(EnterKind.values.length, 0);
  Rect? _origin;
  double _end = 0;
  bool _open = true;

  @override
  void initState() {
    super.initState();
    _origin = widget.fromPress ? PressOrigin.current?.rect : null;
    if (!widget.animate) {
      _open = false;
      return;
    }
    WidgetsBinding.instance.addPostFrameCallback((_) {
      _open = false;
      if (mounted && _end > 0) {
        _clock.animateTo(
          _end,
          duration: Duration(microseconds: (_end * 1000).round()),
        );
      }
    });
  }

  @override
  void dispose() {
    _clock.dispose();
    super.dispose();
  }

  ({double start, double length, Curve curve, double rise})? _join(
    EnterKind kind,
  ) {
    if (!_open) {
      return null;
    }
    final index = _counts[kind.index]++;
    final (delay, length, curve, rise) = switch (kind) {
      EnterKind.key => (index * 22.0, 320.0, Curve$.back, 22.0),
      EnterKind.item => (80 + index * 60.0, 320.0, Curve$.back, 22.0),
      EnterKind.line => (math.min(index, 10) * 50.0, 260.0, Curve$.cubic, 7.0),
      EnterKind.panel => (index * 50.0, 320.0, Curve$.back, 26.0),
    };
    final start = widget.hold.inMilliseconds + delay;
    if (start + length > _end) {
      _end = start + length;
    }
    return (start: start, length: length, curve: curve, rise: rise);
  }

  @override
  Widget build(BuildContext context) =>
      _EnterLink(scope: this, child: widget.child);
}

class _EnterLink extends InheritedWidget {
  const _EnterLink({required this.scope, required super.child});

  final _EnterScopeState scope;

  @override
  bool updateShouldNotify(_EnterLink oldWidget) => false;
}

class Enter extends StatefulWidget {
  const Enter({super.key, required this.kind, required this.child});

  final EnterKind kind;
  final Widget child;

  @override
  State<Enter> createState() => _EnterState();
}

class _EnterState extends State<Enter> {
  _EnterScopeState? _scope;
  ({double start, double length, Curve curve, double rise})? _part;

  @override
  void initState() {
    super.initState();
    final scope = context.getInheritedWidgetOfExactType<_EnterLink>()?.scope;
    _part = scope?._join(widget.kind);
    _scope = _part == null ? null : scope;
  }

  @override
  Widget build(BuildContext context) {
    final part = _part;
    if (part == null) {
      return widget.child;
    }
    return _EnterMotion(
      clock: _scope!._clock,
      start: part.start,
      length: part.length,
      curve: part.curve,
      rise: part.rise,
      origin: widget.kind == EnterKind.key ? _scope!._origin : null,
      root: AppRoot.keyOf(context),
      child: widget.child,
    );
  }
}

class _EnterMotion extends SingleChildRenderObjectWidget {
  const _EnterMotion({
    required this.clock,
    required this.start,
    required this.length,
    required this.curve,
    required this.rise,
    required this.origin,
    required this.root,
    super.child,
  });

  final Animation<double> clock;
  final double start;
  final double length;
  final Curve curve;
  final double rise;
  final Rect? origin;
  final GlobalKey root;

  @override
  RenderObject createRenderObject(BuildContext context) => _RenderEnter(
    clock: clock,
    start: start,
    length: length,
    curve: curve,
    rise: rise,
    origin: origin,
    root: root,
  );
}

class _RenderEnter extends RenderProxyBox {
  _RenderEnter({
    required this.clock,
    required this.start,
    required this.length,
    required this.curve,
    required this.rise,
    required this.origin,
    required this.root,
  });

  final Animation<double> clock;
  final double start;
  final double length;
  final Curve curve;
  final double rise;
  final Rect? origin;
  final GlobalKey root;
  Offset? _from;
  bool _listening = false;

  bool get _done => clock.value >= start + length;

  @override
  void attach(PipelineOwner owner) {
    super.attach(owner);
    if (!_done) {
      clock.addListener(_tick);
      _listening = true;
    }
  }

  @override
  void detach() {
    _stop();
    super.detach();
  }

  void _stop() {
    if (_listening) {
      clock.removeListener(_tick);
      _listening = false;
    }
  }

  void _tick() {
    if (clock.value >= start || _done) {
      markNeedsPaint();
    }
    if (_done) {
      _stop();
    }
  }

  Offset _start() {
    final origin = this.origin;
    if (origin == null) {
      return Offset(0, rise);
    }
    final mine = MatrixUtils.transformPoint(
      getTransformTo(root.currentContext!.findRenderObject()),
      size.center(Offset.zero),
    );
    return origin.center - mine;
  }

  @override
  void paint(PaintingContext context, Offset offset) {
    if (_done) {
      layer = null;
      super.paint(context, offset);
      return;
    }
    final from = _from ??= _start();
    final elapsed = clock.value - start;
    if (elapsed <= 0) {
      return;
    }
    final progress = curve.transform((elapsed / length).clamp(0, 1));
    layer = context.pushOpacity(
      offset + from * (1 - progress),
      (progress.clamp(0, 1) * 255).round(),
      super.paint,
      oldLayer: layer as OpacityLayer?,
    );
  }
}
