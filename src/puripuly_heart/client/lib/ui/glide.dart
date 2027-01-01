import 'package:flutter/rendering.dart';
import 'package:flutter/widgets.dart';

import 'list_bar.dart';
import 'tokens.dart';

class GlideController extends ScrollController {
  GlideController({super.initialScrollOffset});

  @override
  ScrollPosition createScrollPosition(
    ScrollPhysics physics,
    ScrollContext context,
    ScrollPosition? oldPosition,
  ) => GlidePosition(
    physics: physics,
    context: context,
    initialPixels: initialScrollOffset,
    oldPosition: oldPosition,
  );
}

class GlidePosition extends ScrollPositionWithSingleContext {
  GlidePosition({
    required super.physics,
    required super.context,
    super.initialPixels,
    super.oldPosition,
  });

  double _aim = 0;
  double _shift = 0;

  bool get _driven => activity is DrivenScrollActivity;

  double get heading => _driven ? _aim + _shift : pixels;

  void shiftBy(double by) {
    correctPixels(pixels + by);
    if (_driven) {
      _shift += by;
    }
  }

  void rebase(double by) {
    shiftBy(by);
    applyContentDimensions(minScrollExtent + by, maxScrollExtent + by);
  }

  @override
  double setPixels(double newPixels) => super.setPixels(newPixels + _shift);

  @override
  void beginActivity(ScrollActivity? newActivity) {
    _shift = 0;
    super.beginActivity(newActivity);
  }

  @override
  Future<void> animateTo(
    double to, {
    required Duration duration,
    required Curve curve,
  }) {
    _aim = to;
    return super.animateTo(to, duration: duration, curve: curve);
  }

  @override
  void pointerScroll(double delta) {
    final aim = (heading + delta * context.devicePixelRatio).clamp(
      minScrollExtent,
      maxScrollExtent,
    );
    if (aim == pixels && !_driven) {
      return;
    }
    updateUserScrollDirection(
      delta > 0 ? ScrollDirection.reverse : ScrollDirection.forward,
    );
    animateTo(aim, duration: Time.press, curve: Curve$.out);
  }
}

class LeafController extends ScrollController {
  LeafController({required this.step, int leaf = 0})
    : super(initialScrollOffset: leaf * step);

  final double step;

  bool turn(int by) => (position as LeafPosition).turn(by);

  @override
  ScrollPosition createScrollPosition(
    ScrollPhysics physics,
    ScrollContext context,
    ScrollPosition? oldPosition,
  ) => LeafPosition(
    step: step,
    physics: physics,
    context: context,
    initialPixels: initialScrollOffset,
    oldPosition: oldPosition,
  );
}

class LeafPosition extends ScrollPositionWithSingleContext {
  LeafPosition({
    required this.step,
    required super.physics,
    required super.context,
    super.initialPixels,
    super.oldPosition,
  });

  @override
  void pointerScroll(double delta) {}

  final double step;
  late int _leaf = (pixels / step).round();

  bool turn(int by) {
    final to = _leaf + by;
    if (to < 0 || to * step > maxScrollExtent + 1) {
      return false;
    }
    _show(to);
    return true;
  }

  void _show(int leaf) {
    if (leaf != _leaf) {
      _leaf = leaf;
      animateTo(leaf * step, duration: Time.turn, curve: Curve$.cubic);
    }
  }

  @override
  Future<void> ensureVisible(
    RenderObject object, {
    double alignment = 0,
    Duration duration = Duration.zero,
    Curve curve = Curves.ease,
    ScrollPositionAlignmentPolicy alignmentPolicy =
        ScrollPositionAlignmentPolicy.explicit,
    RenderObject? targetRenderObject,
  }) async {
    final top = RenderAbstractViewport.of(object)
        .getOffsetToReveal(object, 0, axis: axis)
        .offset;
    _show((top / step).floor());
  }
}

class Glide extends StatefulWidget {
  const Glide({
    super.key,
    required this.builder,
    this.start = 0,
    this.bar = false,
  });

  final Widget Function(BuildContext context, ScrollController controller)
  builder;
  final double start;
  final bool bar;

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
    child: widget.bar
        ? ListBar(
            controller: _controller,
            child: widget.builder(context, _controller),
          )
        : widget.builder(context, _controller),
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
