import 'dart:math' as math;

import 'package:flutter/gestures.dart';
import 'package:flutter/widgets.dart';

import 'tokens.dart';

typedef _Thumb = ({double top, double length});

_Thumb? _thumbOf(ScrollController controller, double height) {
  if (!controller.hasClients || !controller.position.hasContentDimensions) {
    return null;
  }
  final position = controller.position;
  final range = position.maxScrollExtent - position.minScrollExtent;
  if (range <= 1) {
    return null;
  }
  final shown = position.viewportDimension;
  final length = math.max(56.0, height * shown / (range + shown));
  final past = ((position.pixels - position.minScrollExtent) / range).clamp(
    0.0,
    1.0,
  );
  final share = axisDirectionIsReversed(position.axisDirection)
      ? 1 - past
      : past;
  return (top: (height - length) * share, length: length);
}

class ListBar extends StatefulWidget {
  const ListBar({super.key, required this.controller, required this.child});

  static const width = 24.0;

  final ScrollController controller;
  final Widget child;

  @override
  State<ListBar> createState() => _ListBarState();
}

class _ListBarState extends State<ListBar> {
  double? _grip;
  bool _hover = false;

  double get _height => context.size!.height;

  void _press(PointerDownEvent event) {
    final thumb = _thumbOf(widget.controller, _height);
    if (thumb == null || event.buttons != kPrimaryButton) {
      return;
    }
    final at = event.localPosition.dy - thumb.top;
    final held = at >= 0 && at <= thumb.length;
    setState(() => _grip = held ? at : thumb.length / 2);
    if (!held) {
      _drag(event);
    }
  }

  void _drag(PointerEvent event) {
    final grip = _grip;
    final height = _height;
    final thumb = _thumbOf(widget.controller, height);
    if (grip == null || thumb == null) {
      return;
    }
    final position = widget.controller.position;
    final share = ((event.localPosition.dy - grip) / (height - thumb.length))
        .clamp(0.0, 1.0);
    final past = axisDirectionIsReversed(position.axisDirection)
        ? 1 - share
        : share;
    position.jumpTo(
      position.minScrollExtent +
          (position.maxScrollExtent - position.minScrollExtent) * past,
    );
  }

  void _release(PointerEvent event) => setState(() => _grip = null);

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    return Stack(
      fit: StackFit.expand,
      children: [
        NotificationListener<ScrollMetricsNotification>(
          onNotification: (_) {
            setState(() {});
            return false;
          },
          child: widget.child,
        ),
        if (_thumbOf(widget.controller, 0) != null)
          Positioned(
            top: 0,
            bottom: 0,
            right: 0,
            width: ListBar.width,
            child: MouseRegion(
              opaque: false,
              hitTestBehavior: HitTestBehavior.translucent,
              onEnter: (_) => setState(() => _hover = true),
              onExit: (_) => setState(() => _hover = false),
              child: Listener(
                behavior: HitTestBehavior.translucent,
                onPointerDown: _press,
                onPointerMove: _drag,
                onPointerUp: _release,
                onPointerCancel: _release,
                child: RawGestureDetector(
                  behavior: HitTestBehavior.translucent,
                  excludeFromSemantics: true,
                  gestures: {
                    EagerGestureRecognizer:
                        GestureRecognizerFactoryWithHandlers<
                          EagerGestureRecognizer
                        >(
                          () => EagerGestureRecognizer(
                            supportedDevices: const {
                              PointerDeviceKind.mouse,
                              PointerDeviceKind.touch,
                              PointerDeviceKind.stylus,
                              PointerDeviceKind.invertedStylus,
                            },
                          ),
                          (_) {},
                        ),
                  },
                  child: CustomPaint(
                    painter: _BarPainter(
                      widget.controller,
                      _hover || _grip != null ? tones.stroke : tones.skin,
                    ),
                  ),
                ),
              ),
            ),
          ),
      ],
    );
  }
}

class _BarPainter extends CustomPainter {
  _BarPainter(this.controller, this.color) : super(repaint: controller);

  final ScrollController controller;
  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    final thumb = _thumbOf(controller, size.height);
    if (thumb == null) {
      return;
    }
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        Rect.fromLTWH(size.width / 2 - 5, thumb.top, 10, thumb.length),
        const Radius.circular(5),
      ),
      Paint()..color = color,
    );
  }

  @override
  bool hitTest(Offset position) => false;

  @override
  bool shouldRepaint(_BarPainter old) => true;
}
