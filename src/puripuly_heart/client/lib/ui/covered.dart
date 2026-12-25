import 'package:flutter/widgets.dart';

final covered = ValueNotifier(false);

class EndlessMotion extends AnimationController {
  EndlessMotion({required super.vsync, required super.duration}) {
    covered.addListener(_move);
  }

  bool _playing = false;

  void play() {
    _playing = true;
    _move();
  }

  void rest() {
    _playing = false;
    stop();
  }

  void _move() {
    if (_playing) {
      covered.value ? stop() : repeat();
    }
  }

  @override
  void dispose() {
    covered.removeListener(_move);
    super.dispose();
  }
}
