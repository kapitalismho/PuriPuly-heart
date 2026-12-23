import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:puripuly_client/captions/renderer.dart';
import 'package:puripuly_client/captions/scene.dart';

void main() {
  final lines = jsonDecode(
    File('../../../protocol/values/messages/renderer.json').readAsStringSync(),
  ) as Map<String, Object?>;
  final received = [
    for (final line in lines['to_renderer']! as List<Object?>)
      ToRenderer.fromJson(line! as Map<String, Object?>),
  ];

  test('lines from the core are read as the Rust types write them', () {
    expect(received.map((line) => line.runtimeType), [
      ToRendererStart,
      ToRendererStart,
      ToRendererScene,
      ToRendererScene,
      ToRendererNotice,
      ToRendererClearNotice,
      ToRendererBounds,
      ToRendererLook,
      ToRendererInteraction,
    ]);

    final surface = (received[1] as ToRendererStart).surface as SurfaceDesktop;
    expect(surface.bounds.y, -4);
    expect(surface.look.backgroundAlpha, 0.24);
    expect(surface.mode, InteractionMode.edit);

    final scene = CaptionScene.fromScene(received[3] as ToRendererScene);
    final [own, peer] = scene.blocks;
    expect(scene.revision, 7);
    expect(own.expiry, 1790000000000);
    expect((own.peer, peer.peer), (false, true));
    expect(peer.primary.text, '漢字');
  });

  test('lines to the core have the form the Rust types read', () {
    const sent = <FromRenderer>[
      FromRendererReady(),
      FromRendererApplied(scene: 7),
      FromRendererFailed(
        reason: FailureReason.openvrInitFailed,
        native: NativeFailure(stage: 'openvr_init', code: 301),
        cleanup: CleanupFailure(reason: FailureReason.shutdownCleanupFailed),
      ),
      FromRendererFailed(
        reason: FailureReason.windowBoundsFailed,
        phase: RendererPhase.connected,
      ),
      FromRendererStopped(reason: StopReason.runtimeQuit),
      FromRendererMoved(x: 12, y: 40, width: 960, height: 320),
      FromRendererInteraction(mode: InteractionMode.edit),
    ];

    expect([for (final line in sent) line.toJson()], lines['from_renderer']);
  });
}
