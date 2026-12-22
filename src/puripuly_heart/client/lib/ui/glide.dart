import 'package:flutter/rendering.dart';
import 'package:flutter/widgets.dart';

import 'tokens.dart';

class GlideController extends ScrollController {
  GlideController({super.initialScrollOffset});

  @override
  ScrollPosition createScrollPosition(
    ScrollPhysics physics,
    ScrollContext context,
    ScrollPosition? oldPosition,
  ) => _GlidePosition(
    physics: physics,
    context: context,
    initialPixels: initialScrollOffset,
    oldPosition: oldPosition,
  );
}

class _GlidePosition extends ScrollPositionWithSingleContext {
  _GlidePosition({
    required super.physics,
    required super.context,
    super.initialPixels,
    super.oldPosition,
  });

  double? _aim;

  @override
  void pointerScroll(double delta) {
    final from = activity is DrivenScrollActivity ? _aim ?? pixels : pixels;
    final aim = (from + delta).clamp(minScrollExtent, maxScrollExtent);
    if (aim == pixels && activity is! DrivenScrollActivity) {
      return;
    }
    _aim = aim;
    updateUserScrollDirection(
      delta > 0 ? ScrollDirection.reverse : ScrollDirection.forward,
    );
    animateTo(aim, duration: Time.press, curve: Curve$.out);
  }
}

class Glide extends StatefulWidget {
  const Glide({
    super.key,
    required this.builder,
    this.reverse = false,
    this.start = 0,
  });

  final Widget Function(BuildContext context, ScrollController controller)
  builder;
  final bool reverse;
  final double start;

  @override
  State<Glide> createState() => _GlideState();
}

class _GlideState extends State<Glide> {
  late final _controller = GlideController(initialScrollOffset: widget.start);

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => ScrollConfiguration(
    behavior: const PlainScroll(),
    child: widget.builder(context, _controller),
  );
}

class PlainScroll extends ScrollBehavior {
  const PlainScroll();

  @override
  Widget buildScrollbar(
    BuildContext context,
    Widget child,
    ScrollableDetails details,
  ) => child;

  @override
  Widget buildOverscrollIndicator(
    BuildContext context,
    Widget child,
    ScrollableDetails details,
  ) => child;

  @override
  ScrollPhysics getScrollPhysics(BuildContext context) =>
      const ClampingScrollPhysics();
}
