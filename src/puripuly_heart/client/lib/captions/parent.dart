import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:ui';

import 'renderer.dart';
import 'scene.dart';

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

final class CaptionParent {
  Future<CaptionStart?> open(void Function(CaptionOrder order) onOrder) async {
    final opening = Completer<CaptionStart?>();
    SurfaceDesktop? surface;
    stdin.transform(utf8.decoder).transform(const LineSplitter()).listen(
      (line) {
        if (opening.isCompleted) {
          onOrder(_order(ToRenderer.fromJson(_read(line))));
          return;
        }
        try {
          final message = _read(line);
          if (surface case final surface?) {
            opening.complete(_start(surface, ToRenderer.fromJson(message)));
          } else {
            surface = _surface(message);
          }
        } on CaptionFailure catch (failure) {
          opening.completeError(failure);
        } on Object {
          opening.completeError(const CaptionFailure('manifest_invalid'));
        }
      },
      onDone: () =>
          opening.isCompleted ? onOrder(const Stop()) : opening.complete(),
    );
    return opening.future;
  }

  static Map<String, Object?> _read(String line) =>
      jsonDecode(line) as Map<String, Object?>;

  static SurfaceDesktop _surface(Map<String, Object?> line) {
    if (line case {'type': 'start', 'contract': final int contract}
        when contract != rendererContract) {
      throw const CaptionFailure('contract_mismatch');
    }
    return switch (ToRenderer.fromJson(line)) {
      ToRendererStart(:final SurfaceDesktop surface) => surface,
      _ => throw const CaptionFailure('manifest_invalid'),
    };
  }

  static CaptionStart _start(SurfaceDesktop surface, ToRenderer scene) =>
      CaptionStart(
        locale: surface.locale,
        place: _rect(surface.bounds),
        opacity: surface.look.backgroundAlpha,
        swapped: surface.look.swapCaptionLanguages,
        editing: surface.mode == InteractionMode.edit,
        scene: switch (scene) {
          ToRendererScene() => CaptionScene.fromScene(scene),
          _ => throw const CaptionFailure('manifest_invalid'),
        },
      );

  static CaptionOrder _order(ToRenderer message) => switch (message) {
    ToRendererScene() => ShowScene(CaptionScene.fromScene(message)),
    ToRendererBounds(:final x, :final y, :final width, :final height) => Place(
      Rect.fromLTWH(x, y, width, height),
    ),
    ToRendererLook(:final backgroundAlpha, :final swapCaptionLanguages) =>
      Dress(opacity: backgroundAlpha, swapped: swapCaptionLanguages),
    ToRendererInteraction(:final mode) => Unlock(
      editing: mode == InteractionMode.edit,
    ),
    ToRendererStart() => throw FormatException(
      'unexpected message',
      message.runtimeType,
    ),
  };

  static Rect _rect(Bounds bounds) =>
      Rect.fromLTWH(bounds.x, bounds.y, bounds.width, bounds.height);

  void _tell(FromRenderer message) =>
      stdout.writeln(jsonEncode(message.toJson()));

  void ready() => _tell(const FromRendererReady());

  void applied(CaptionScene scene) =>
      _tell(FromRendererApplied(scene: scene.revision));

  void unlocked({required bool editing}) => _tell(
    FromRendererInteraction(
      mode: editing ? InteractionMode.edit : InteractionMode.passThrough,
    ),
  );

  void moved(Rect place) => _tell(
    FromRendererMoved(
      x: place.left,
      y: place.top,
      width: place.width,
      height: place.height,
    ),
  );

  void failed(String reason, {required String phase}) => _tell(
    FromRendererFailed(
      reason: FailureReason.fromJson(reason),
      phase: RendererPhase.fromJson(phase),
    ),
  );

  Future<void> close() =>
      stdout.flush().timeout(const Duration(seconds: 1), onTimeout: () {});
}
