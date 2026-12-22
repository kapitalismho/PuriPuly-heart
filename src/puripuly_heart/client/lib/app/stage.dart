import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/gestures.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/widgets.dart';

import '../ui/enter.dart';
import '../ui/press.dart';
import '../ui/tokens.dart';
import 'model.dart';
import 'nav.dart';

final class PanelSpec {
  const PanelSpec({
    required this.id,
    required this.box,
    required this.child,
    this.color,
    this.clip = false,
    this.page,
    this.radius = panelRadius,
    this.still = false,
  });

  final String id;
  final Rect box;
  final Widget child;
  final Color? color;
  final bool clip;
  final int? page;
  final double radius;
  final bool still;
}

const pageStep = 641.0;

class Board extends StatefulWidget {
  const Board({super.key, required this.panels, this.animate = true});

  final List<PanelSpec> panels;
  final bool animate;

  @override
  State<Board> createState() => _BoardState();
}

class _BoardState extends State<Board> {
  late final bool _grows;

  @override
  void initState() {
    super.initState();
    _grows = widget.animate && growthOrigin() != null;
  }

  @override
  Widget build(BuildContext context) {
    final nav = context.app.nav;
    return EnterScope(
      animate: widget.animate && !_grows,
      fromPress: false,
      child: ListenableBuilder(
        listenable: nav,
        builder: (context, _) => Stack(
          clipBehavior: Clip.none,
          children: [
            for (final panel in widget.panels)
              _PanelView(
                key: ValueKey(panel.id),
                spec: panel,
                shown: nav.page,
                grow: widget.animate,
              ),
          ],
        ),
      ),
    );
  }
}

Rect? growthOrigin() {
  final origin = PressOrigin.current?.rect;
  if (origin == null || origin.top >= designHeight - barHeight) {
    return null;
  }
  return origin.shift(const Offset(-contentLeft, -contentTop));
}

class _PanelView extends StatefulWidget {
  const _PanelView({
    super.key,
    required this.spec,
    required this.shown,
    required this.grow,
  });

  final PanelSpec spec;
  final int shown;
  final bool grow;

  @override
  State<_PanelView> createState() => _PanelViewState();
}

class _PanelViewState extends State<_PanelView>
    with SingleTickerProviderStateMixin {
  static const _flow = 640;

  late final _motion = AnimationController(vsync: this);
  late Rect _from;
  late Rect _to = _target;
  bool _flows = false;
  int _direction = 0;

  Rect get _target => switch (widget.spec.page) {
    null => widget.spec.box,
    final page => widget.spec.box.translate(
      0,
      (page - widget.shown) * pageStep,
    ),
  };

  @override
  void initState() {
    super.initState();
    final origin = widget.grow ? growthOrigin() : null;
    _from = origin ?? _to;
    if (origin != null) {
      _run(Time.move);
    } else {
      _motion.value = 1;
    }
  }

  void _run(Duration duration) {
    _motion
      ..duration = duration
      ..forward(from: 0);
  }

  @override
  void didUpdateWidget(_PanelView old) {
    super.didUpdateWidget(old);
    final target = _target;
    if (target == _to) {
      return;
    }
    _from = _now;
    _to = target;
    _flows = old.shown != widget.shown;
    _direction = (widget.shown - old.shown).sign;
    _run(_flows ? const Duration(milliseconds: _flow) : Time.move);
  }

  Rect get _now {
    if (!_motion.isAnimating) {
      return _to;
    }
    final t = _motion.value;
    if (!_flows) {
      return Rect.lerp(_from, _to, Curve$.cubic.transform(t))!;
    }
    final delay = widget.spec.box.left / contentWidth * 80;
    final elapsed = ((t * _flow - delay) / 560).clamp(0.0, 1.0);
    return Rect.lerp(_from, _to, Curve$.back.transform(elapsed))!;
  }

  double get _squash {
    if (!_flows || !_motion.isAnimating) {
      return 0;
    }
    final t = (_motion.value * _flow / 560).clamp(0.0, 1.0);
    return t < .35
        ? Curve$.out.transform(t / .35)
        : 1 - Curve$.out.transform((t - .35) / .65);
  }

  @override
  void dispose() {
    _motion.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final spec = widget.spec;
    final growing = _from.size != _to.size;
    Widget body = RepaintBoundary(child: spec.child);
    if (spec.page != null) {
      body = AnimatedBuilder(
        animation: _motion,
        child: body,
        builder: (context, child) {
          final squash = _squash;
          return squash == 0
              ? child!
              : Transform(
                  alignment: Alignment.center,
                  transform: Matrix4.diagonal3Values(1, 1 - .015 * squash, 1)
                    ..setTranslationRaw(0, _direction * 14 * squash, 0),
                  child: child,
                );
        },
      );
    }
    return AnimatedBuilder(
      animation: _motion,
      child: body,
      builder: (context, child) {
        final rect = _now;
        var view = child!;
        if (growing && _motion.isAnimating) {
          view = OverflowBox(
            alignment: Alignment.center,
            minWidth: _to.width,
            maxWidth: _to.width,
            minHeight: _to.height,
            maxHeight: _to.height,
            child: view,
          );
        }
        if (spec.color case final color?) {
          view = DecoratedBox(
            decoration: BoxDecoration(
              color: color,
              borderRadius: BorderRadius.circular(spec.radius),
            ),
            child: spec.clip || (growing && _motion.isAnimating)
                ? ClipRRect(
                    borderRadius: BorderRadius.circular(spec.radius),
                    child: view,
                  )
                : view,
          );
        }
        return Positioned.fromRect(
          rect: rect,
          child: Visibility(
            visible: spec.page == null || _visible(rect),
            maintainState: true,
            child: spec.still
                ? view
                : Enter(kind: EnterKind.panel, child: view),
          ),
        );
      },
    );
  }

  static bool _visible(Rect rect) =>
      rect.bottom + 16 > 56 - contentTop &&
      rect.top < designHeight - barHeight - contentTop;
}

class Stage extends StatefulWidget {
  const Stage({super.key, required this.builder});

  final Widget Function(BuildContext context, Place place) builder;

  @override
  State<Stage> createState() => StageState();
}

class StageState extends State<Stage> with TickerProviderStateMixin {
  static const _threshold = 60.0;
  static const _cooldown = Duration(milliseconds: 620);
  static const _sameRoll = Duration(milliseconds: 320);

  late final _swipe = AnimationController(vsync: this);
  late final _pull = AnimationController.unbounded(vsync: this);
  Offset _from = Offset.zero;
  Offset _to = Offset.zero;
  bool _arriving = false;
  double _rolled = 0;
  DateTime _held = DateTime.fromMillisecondsSinceEpoch(0);
  DateTime _scrolled = DateTime.fromMillisecondsSinceEpoch(0);
  Timer? _rest;

  late final Nav _nav = context.app.nav;

  @override
  void dispose() {
    _rest?.cancel();
    _swipe.dispose();
    _pull.dispose();
    super.dispose();
  }

  bool scrolled(ScrollNotification notification) {
    if (notification is ScrollUpdateNotification &&
        notification.metrics.axis == Axis.vertical) {
      _scrolled = DateTime.now();
    }
    return false;
  }

  void _wheel(PointerScrollEvent event) {
    final now = DateTime.now();
    if (now.difference(_scrolled) < _sameRoll) {
      _scrolled = now;
      return;
    }
    final nav = _nav;
    if (now.isBefore(_held) || nav.covers.isNotEmpty) {
      return;
    }
    final delta = event.scrollDelta.dy;
    final next = switch (nav.place) {
      Place.dash => (-1, Place.chat),
      Place.chat => (1, Place.dash),
      _ => null,
    };
    if (nav.place == Place.about ||
        delta == 0 ||
        (next != null && delta.sign != next.$1)) {
      return;
    }
    _rolled += delta;
    if (_rolled.abs() < _threshold) {
      _pull.value = -_rolled * .35;
      _rest?.cancel();
      _rest = Timer(const Duration(milliseconds: 130), () {
        _rolled = 0;
        _pull.animateTo(
          0,
          duration: const Duration(milliseconds: 280),
          curve: Curve$.back,
        );
      });
      return;
    }
    final direction = _rolled.sign.toInt();
    _rolled = 0;
    _rest?.cancel();
    _held = now.add(_cooldown);
    _pull.value = 0;
    if (next != null) {
      unawaited(_swap(next.$2, direction));
    } else if (!nav.turn(direction)) {
      unawaited(_bump(direction));
    }
  }

  Future<void> _bump(int direction) async {
    await _pull.animateTo(
      -direction * 22.0,
      duration: const Duration(milliseconds: 147),
      curve: Curve$.out,
    );
    await _pull.animateTo(
      0,
      duration: const Duration(milliseconds: 273),
      curve: Curve$.out,
    );
  }

  Future<void> _swap(Place to, int direction) async {
    _arriving = false;
    _from = Offset.zero;
    _to = Offset(0, -direction * 120);
    _swipe.duration = const Duration(milliseconds: 130);
    await _swipe.forward(from: 0);
    if (!mounted) {
      return;
    }
    _nav.go(to, arrival: Arrival.still);
    _arriving = true;
    _from = Offset(0, direction * 170);
    _to = Offset.zero;
    _swipe.duration = const Duration(milliseconds: 340);
    await _swipe.forward(from: 0);
  }

  @override
  Widget build(BuildContext context) => Listener(
    onPointerSignal: (event) {
      if (event is PointerScrollEvent) {
        GestureBinding.instance.pointerSignalResolver.register(
          event,
          (event) => _wheel(event as PointerScrollEvent),
        );
      }
    },
    behavior: HitTestBehavior.translucent,
    child: NotificationListener<ScrollNotification>(
      onNotification: scrolled,
      child: AnimatedBuilder(
        animation: Listenable.merge([_swipe, _pull]),
        child: ListenableBuilder(
          listenable: _nav,
          builder: (context, _) => KeyedSubtree(
            key: ValueKey(_nav.visit),
            child: widget.builder(context, _nav.place),
          ),
        ),
        builder: (context, child) {
          final moving = _swipe.isAnimating;
          final t = moving
              ? (_arriving ? Curve$.cubic : Curve$.out).transform(_swipe.value)
              : 1.0;
          final offset = moving
              ? Offset.lerp(_from, _to, t)!
              : (_swipe.isCompleted && !_arriving ? _to : Offset.zero);
          final opacity = moving
              ? (_arriving ? t : 1 - t)
              : (_swipe.isCompleted && !_arriving ? 0.0 : 1.0);
          return Transform.translate(
            offset: offset + Offset(0, _pull.value),
            child: _Fade(opacity: opacity, child: child),
          );
        },
      ),
    ),
  );
}

class _Fade extends SingleChildRenderObjectWidget {
  const _Fade({required this.opacity, super.child});

  final double opacity;

  @override
  RenderObject createRenderObject(BuildContext context) =>
      RenderOpacity(opacity: opacity);

  @override
  void updateRenderObject(BuildContext context, RenderOpacity renderObject) =>
      renderObject.opacity = opacity;
}

class ShakeOn extends StatefulWidget {
  const ShakeOn({super.key, required this.signal, required this.child});

  final ValueNotifier<int> signal;
  final Widget child;

  @override
  State<ShakeOn> createState() => _ShakeOnState();
}

class _ShakeOnState extends State<ShakeOn> with SingleTickerProviderStateMixin {
  static const _steps = [0.0, 1.0, -.75, .5, -.25, 0.0];

  late final _motion = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 280),
  );

  @override
  void initState() {
    super.initState();
    widget.signal.addListener(_shake);
  }

  @override
  void didUpdateWidget(ShakeOn old) {
    super.didUpdateWidget(old);
    if (old.signal != widget.signal) {
      old.signal.removeListener(_shake);
      widget.signal.addListener(_shake);
    }
  }

  void _shake() => _motion.forward(from: 0);

  @override
  void dispose() {
    widget.signal.removeListener(_shake);
    _motion.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => AnimatedBuilder(
    animation: _motion,
    child: widget.child,
    builder: (context, child) {
      final at = Curves.easeInOut.transform(_motion.value) * 5;
      final step = math.min(at.floor(), 4);
      final x = _steps[step] + (_steps[step + 1] - _steps[step]) * (at - step);
      return Transform.translate(offset: Offset(x * 12, 0), child: child);
    },
  );
}
