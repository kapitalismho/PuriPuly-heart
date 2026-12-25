import 'package:flutter/widgets.dart';

import '../ui/gesture_art.dart';

final class Passage {
  Passage({required TickerProvider vsync, required bool open})
    : shown = AnimationController(vsync: vsync, value: open ? 1 : 0);

  static const _length = 620.0;

  final AnimationController shown;
  double sway = 0;

  double part(double start, double length, Curve curve) =>
      during(shown.value * _length, start, length, curve);

  TickerFuture scroll(double to) => shown.animateTo(
    to,
    duration: Duration(
      milliseconds: (_length * (to - shown.value).abs()).round(),
    ),
  );

  static Passage of(BuildContext context) =>
      context.getInheritedWidgetOfExactType<PassageScope>()!.passage;
}

class PassageScope extends InheritedWidget {
  const PassageScope({super.key, required this.passage, required super.child});

  final Passage passage;

  @override
  bool updateShouldNotify(PassageScope old) => passage != old.passage;
}
