import 'package:flutter/widgets.dart';

import 'tokens.dart';

class Rise extends StatefulWidget {
  const Rise({
    super.key,
    required this.child,
    this.animate = true,
    this.grow = false,
    this.by = 5,
    this.duration = const Duration(milliseconds: 195),
    this.delay = Duration.zero,
    this.curve = Curve$.out,
  });

  final Widget child;
  final bool animate;
  final bool grow;
  final double by;
  final Duration duration;
  final Duration delay;
  final Curve curve;

  @override
  State<Rise> createState() => _RiseState();
}

class _RiseState extends State<Rise> with SingleTickerProviderStateMixin {
  AnimationController? _motion;

  @override
  void initState() {
    super.initState();
    if (widget.animate) {
      _motion = AnimationController(
        vsync: this,
        duration: widget.delay + widget.duration,
      )..forward();
    }
  }

  @override
  void dispose() {
    _motion?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final motion = _motion;
    if (motion == null) {
      return widget.child;
    }
    final total = widget.delay + widget.duration;
    final shown = motion.drive(
      CurveTween(
        curve: Interval(
          widget.delay.inMicroseconds / total.inMicroseconds,
          1,
          curve: widget.curve,
        ),
      ),
    );
    final risen = AnimatedBuilder(
      animation: motion,
      child: widget.child,
      builder: (context, child) => Opacity(
        opacity: shown.value.clamp(0, 1),
        child: Transform.translate(
          offset: Offset(0, widget.by * (1 - shown.value)),
          child: child,
        ),
      ),
    );
    return widget.grow
        ? SizeTransition(
            sizeFactor: shown,
            alignment: Alignment.topLeft,
            child: risen,
          )
        : risen;
  }
}
