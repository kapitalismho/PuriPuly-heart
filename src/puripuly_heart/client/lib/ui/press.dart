import 'package:flutter/gestures.dart';
import 'package:flutter/widgets.dart';

import 'tokens.dart';

final class PressOrigin {
  const PressOrigin(this.rect, this.radius, this.face);

  final Rect rect;
  final double radius;
  final Color? face;

  static PressOrigin? current;

  static void during(PressOrigin origin, VoidCallback action) {
    current = origin;
    action();
    WidgetsBinding.instance
      ..addPostFrameCallback((_) {
        if (identical(current, origin)) {
          current = null;
        }
      })
      ..ensureVisualUpdate();
  }
}

class AppRoot extends InheritedWidget {
  const AppRoot({super.key, required this.root, required super.child});

  final GlobalKey root;

  static GlobalKey keyOf(BuildContext context) =>
      context.getInheritedWidgetOfExactType<AppRoot>()!.root;

  static RenderBox boxOf(BuildContext context) =>
      keyOf(context).currentContext!.findRenderObject()! as RenderBox;

  @override
  bool updateShouldNotify(AppRoot oldWidget) => root != oldWidget.root;
}

Rect rectIn(BuildContext context) {
  final box = context.findRenderObject()! as RenderBox;
  return MatrixUtils.transformRect(
    box.getTransformTo(AppRoot.boxOf(context)),
    Offset.zero & box.size,
  );
}

class Pressable extends StatefulWidget {
  const Pressable({
    super.key,
    required this.builder,
    this.onTap,
    this.cursor,
    this.focusable = true,
    this.radius = 0,
    this.face,
    this.label,
    this.selected,
    this.toggled,
    this.lift,
  });

  final Widget Function(BuildContext context, bool hover, bool down) builder;
  final VoidCallback? onTap;
  final MouseCursor? cursor;
  final bool focusable;
  final double radius;
  final Color? face;
  final String? label;
  final bool? selected;
  final bool? toggled;
  final double Function(bool hover, bool down)? lift;

  @override
  State<Pressable> createState() => _PressableState();
}

class _PressableState extends State<Pressable> {
  static final _claimed = <int>{};

  final _content = GlobalKey();
  bool _hover = false;
  bool _focus = false;
  int? _pointer;

  @override
  void didUpdateWidget(Pressable old) {
    super.didUpdateWidget(old);
    if (widget.onTap == null && old.onTap != null) {
      _claimed.remove(_pointer);
      _pointer = null;
      _hover = false;
      _focus = false;
    }
  }

  @override
  void dispose() {
    _claimed.remove(_pointer);
    super.dispose();
  }

  void _release() {
    final pointer = _pointer;
    if (pointer == null) {
      return;
    }
    _claimed.remove(pointer);
    if (mounted) {
      setState(() => _pointer = null);
    }
  }

  void _down(PointerDownEvent event) {
    if (event.buttons != kPrimaryButton || !_claimed.add(event.pointer)) {
      return;
    }
    setState(() => _pointer = event.pointer);
  }

  void _tap() {
    final onTap = widget.onTap;
    if (onTap == null) {
      return;
    }
    PressOrigin.during(
      PressOrigin(rectIn(context), widget.radius, widget.face),
      onTap,
    );
  }

  @override
  Widget build(BuildContext context) {
    Widget child = KeyedSubtree(
      key: _content,
      child: widget.builder(context, _hover, _pointer != null),
    );
    if (_focus) {
      child = CustomPaint(
        foregroundPainter: _FocusRing(
          Tones.of(context).on,
          widget.radius,
          widget.lift?.call(_hover, _pointer != null) ?? 0,
        ),
        child: child,
      );
    }
    if (widget.onTap == null) {
      return MouseRegion(
        cursor: widget.cursor ?? MouseCursor.defer,
        child: child,
      );
    }
    final cursor = widget.cursor ?? SystemMouseCursors.click;
    final face = Listener(
      behavior: HitTestBehavior.opaque,
      onPointerDown: _down,
      onPointerUp: (_) => _release(),
      onPointerCancel: (_) => _release(),
      child: GestureDetector(
        excludeFromSemantics: true,
        behavior: HitTestBehavior.opaque,
        onTap: _tap,
        onTapCancel: _release,
        child: child,
      ),
    );
    return Semantics(
      container: true,
      button: true,
      enabled: true,
      selected: widget.selected,
      toggled: widget.toggled,
      label: widget.label,
      excludeSemantics: widget.label != null,
      onTap: _tap,
      child: widget.focusable
          ? FocusableActionDetector(
              mouseCursor: cursor,
              onShowHoverHighlight: (value) => setState(() => _hover = value),
              onShowFocusHighlight: (value) => setState(() => _focus = value),
              actions: {
                ActivateIntent: CallbackAction<ActivateIntent>(
                  onInvoke: (_) {
                    _tap();
                    return null;
                  },
                ),
              },
              child: face,
            )
          : MouseRegion(
              cursor: cursor,
              onEnter: (_) => setState(() => _hover = true),
              onExit: (_) => setState(() => _hover = false),
              child: face,
            ),
    );
  }
}

class Squeeze extends StatelessWidget {
  const Squeeze({super.key, required this.down, required this.child});

  final bool down;
  final Widget child;

  @override
  Widget build(BuildContext context) => AnimatedScale(
    duration: Time.tap,
    curve: Curve$.out,
    scale: down ? .96 : 1,
    child: child,
  );
}

class _FocusRing extends CustomPainter {
  const _FocusRing(this.color, this.radius, this.lift);

  final Color color;
  final double radius;
  final double lift;

  @override
  void paint(Canvas canvas, Size size) {
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        (Offset(0, lift) & size).inflate(5.5),
        Radius.circular(radius + 5.5),
      ),
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 5
        ..color = color,
    );
  }

  @override
  bool shouldRepaint(_FocusRing old) =>
      old.color != color || old.radius != radius || old.lift != lift;
}

void aim(FocusScopeNode scope, double dx, double dy) {
  final keys = [
    for (final node in scope.traversalDescendants)
      if (node.context?.findAncestorStateOfType<_PressableState>()
          case final key?)
        (node, key.widget.selected ?? false),
  ];
  if (keys.isEmpty) {
    return;
  }
  final current = keys
      .where((key) => identical(key.$1, FocusManager.instance.primaryFocus))
      .firstOrNull;
  final FocusNode next;
  if (current == null) {
    next = keys.firstWhere((key) => key.$2, orElse: () => keys.first).$1;
  } else {
    final from = current.$1.rect.center;
    double far(FocusNode node) {
      final way = node.rect.center - from;
      final along = way.dx * dx + way.dy * dy;
      return along > 4
          ? along + 3 * (way.dx * dy + way.dy * dx).abs()
          : double.infinity;
    }

    next = keys
        .map((key) => key.$1)
        .reduce((best, node) => far(node) < far(best) ? node : best);
    if (far(next) == double.infinity) {
      return;
    }
  }
  next.requestFocus();
  for (final policy in const [
    ScrollPositionAlignmentPolicy.keepVisibleAtEnd,
    ScrollPositionAlignmentPolicy.keepVisibleAtStart,
  ]) {
    Scrollable.ensureVisible(
      next.context!,
      duration: Time.press,
      curve: Curve$.out,
      alignmentPolicy: policy,
    );
  }
}
