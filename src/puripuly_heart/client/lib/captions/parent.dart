import 'dart:ui';

import 'pipe_parent.dart';
import 'scene.dart';
import 'socket_parent.dart';

final class CaptionFailure implements Exception {
  const CaptionFailure(this.reason);

  final String reason;
}

final class CaptionStart {
  const CaptionStart({
    required this.locale,
    required this.place,
    required this.opacity,
    required this.swapped,
    required this.editing,
    required this.scene,
  });

  final String locale;
  final Rect place;
  final double opacity;
  final bool swapped;
  final bool editing;
  final CaptionScene scene;
}

sealed class CaptionOrder {
  const CaptionOrder();
}

final class ShowScene extends CaptionOrder {
  const ShowScene(this.scene);

  final CaptionScene scene;
}

final class Place extends CaptionOrder {
  const Place(this.bounds);

  final Rect bounds;
}

final class Dress extends CaptionOrder {
  const Dress({required this.opacity, required this.swapped});

  final double opacity;
  final bool swapped;
}

final class Unlock extends CaptionOrder {
  const Unlock({required this.editing});

  final bool editing;
}

final class Stop extends CaptionOrder {
  const Stop();
}

abstract interface class CaptionParent {
  factory CaptionParent(List<String> arguments) =>
      arguments.contains('--config') ? SocketParent(arguments) : PipeParent();

  Future<CaptionStart?> open(
    void Function(CaptionOrder order) onOrder,
    void Function(String reason) onLost,
  );

  void visible();
  void ready();
  void applied(CaptionScene scene);
  void unlocked({required bool editing});
  void moved(Rect place);
  void failed(
    String reason, {
    required String phase,
    required bool ready,
    Rect? place,
  });
  void leaving();
  void left();
  Future<void> close();
}
