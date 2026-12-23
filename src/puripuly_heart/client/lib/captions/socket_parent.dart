import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:ui';

import 'parent.dart';
import 'scene.dart';

const _contract = 17;
const _generation = 1;
const _capabilities = {
  'execution_contract': {'version': 1, 'revision': 'r2'},
  'speaker_identity_presentation': {
    'version': 2,
    'policy': 'immutable_first_readable_style',
  },
};

final class _Manifest {
  const _Manifest._({
    required this.instance,
    required this.bridge,
    required this.token,
    required this.locale,
    required this.deadline,
  });

  factory _Manifest.read(List<String> arguments) {
    final option = arguments.indexOf('--config');
    if (option + 1 >= arguments.length) {
      throw const CaptionFailure('manifest_invalid');
    }
    final int contract;
    final _Manifest manifest;
    try {
      final json = jsonDecode(
        File(arguments[option + 1]).readAsStringSync(),
      ) as Map<String, Object?>;
      contract = json['contract_version']! as int;
      manifest = _Manifest._(
        instance: json['overlay_instance_id']! as String,
        bridge: Uri.parse(json['bridge_url']! as String),
        token: json['session_token']! as String,
        locale: json['locale']! as String,
        deadline: Duration(milliseconds: json['startup_deadline_ms']! as int),
      );
    } on Object {
      throw const CaptionFailure('manifest_invalid');
    }
    if (contract != _contract) {
      throw const CaptionFailure('contract_mismatch');
    }
    final bridge = manifest.bridge;
    if (bridge.scheme != 'ws' ||
        bridge.userInfo.isNotEmpty ||
        !const {'127.0.0.1', '::1'}.contains(bridge.host) ||
        !bridge.hasPort) {
      throw const CaptionFailure('manifest_invalid');
    }
    return manifest;
  }

  final String instance;
  final Uri bridge;
  final String token;
  final String locale;
  final Duration deadline;
}

final class SocketParent implements CaptionParent {
  SocketParent(this._arguments);

  final List<String> _arguments;
  String? _instance;
  WebSocket? _socket;

  @override
  Future<CaptionStart?> open(
    void Function(CaptionOrder order) onOrder,
    void Function(String reason) onLost,
  ) async {
    final manifest = _Manifest.read(_arguments);
    _instance = manifest.instance;
    final WebSocket socket;
    try {
      socket = await WebSocket.connect(
        '${manifest.bridge}',
        compression: CompressionOptions.compressionOff,
        customClient: HttpClient()..findProxy = (_) => 'DIRECT',
      ).timeout(manifest.deadline);
    } on Exception {
      throw const CaptionFailure('bridge_auth_failed');
    }
    _socket = socket;
    final first = Completer<Map<String, Object?>>();
    socket.listen(
      (raw) {
        final message = jsonDecode(raw as String) as Map<String, Object?>;
        if (!first.isCompleted) {
          first.complete(message);
          return;
        }
        try {
          if (_order(message) case final order?) {
            onOrder(order);
          }
        } on CaptionFailure catch (failure) {
          onLost(failure.reason);
        }
      },
      onError: (_) {},
      onDone: () {
        if (first.isCompleted) {
          onLost('runtime_disconnected');
        } else {
          first.completeError(const CaptionFailure('renderer_init_failed'));
        }
      },
    );
    socket.add(
      jsonEncode({
        'type': 'auth',
        'session_token': manifest.token,
        'contract_version': _contract,
        'overlay_instance_id': manifest.instance,
        'runtime_generation': _generation,
        'capabilities': _capabilities,
      }),
    );
    final opening = await first.future.timeout(
      manifest.deadline,
      onTimeout: () => throw const CaptionFailure('renderer_init_failed'),
    );
    return switch (opening['type']) {
      'snapshot' => _start(manifest.locale, opening),
      'auth_error' => throw const CaptionFailure('bridge_auth_failed'),
      _ => throw const CaptionFailure('renderer_init_failed'),
    };
  }

  static CaptionStart _start(String locale, Map<String, Object?> opening) {
    final controls = opening['startup_runtime_controls'];
    if (controls is! List) {
      throw const CaptionFailure('runtime_control_invalid');
    }
    Rect? place;
    var look = const Dress(opacity: .6, swapped: false);
    var editing = true;
    for (final order in controls.map(_control)) {
      switch (order) {
        case Place(:final bounds):
          place = bounds;
        case final Dress order:
          look = order;
        case Unlock(editing: final asked):
          editing = asked;
        case ShowScene() || Stop() || null:
          break;
      }
    }
    if (place == null) {
      throw const CaptionFailure('window_bounds_failed');
    }
    return CaptionStart(
      locale: locale,
      place: place,
      opacity: look.opacity,
      swapped: look.swapped,
      editing: editing,
      scene: CaptionScene.fromSnapshot(opening),
    );
  }

  static CaptionOrder? _order(Map<String, Object?> message) =>
      switch (message['type']) {
        'shutdown' => const Stop(),
        'snapshot' => ShowScene(CaptionScene.fromSnapshot(message)),
        'runtime_control' => _control(message['payload']),
        _ => null,
      };

  static CaptionOrder? _control(Object? control) => switch (control) {
    {'command': 'set_interaction_mode', 'mode': 'edit'} => const Unlock(
      editing: true,
    ),
    {'command': 'set_interaction_mode', 'mode': 'pass_through'} => const Unlock(
      editing: false,
    ),
    {
      'command': 'apply_window_bounds',
      'x': final num x,
      'y': final num y,
      'width': final num width && >= 480,
      'height': final num height && >= 160,
    } =>
      Place(
        Rect.fromLTWH(
          x.toDouble(),
          y.toDouble(),
          width.toDouble(),
          height.toDouble(),
        ),
      ),
    {
      'command': 'apply_visual_config',
      'background_alpha': final num opacity && >= 0 && <= 1,
    } =>
      Dress(
        opacity: opacity.toDouble(),
        swapped: control['swap_caption_languages'] == true,
      ),
    {'command': String _} => null,
    _ => throw const CaptionFailure('runtime_control_invalid'),
  };

  void _tell(String type, [Map<String, Object?> details = const {}]) {
    final event = _event(type, details);
    _send(event);
    stdout.writeln(event);
  }

  String _event(String type, Map<String, Object?> details) =>
      jsonEncode({'type': type, 'overlay_instance_id': ?_instance, ...details});

  void _send(String event) {
    if (_socket case final socket? when socket.readyState == WebSocket.open) {
      socket.add(event);
    }
  }

  void _happened(Map<String, Object?> payload) =>
      _send(_event('overlay_event', {'payload': payload}));

  @override
  void visible() =>
      _tell('desktop_first_visible', const {'generation': _generation});

  @override
  void ready() => _tell('overlay_ready', const {
    'runtime_generation': _generation,
    'generation': _generation,
    'capabilities': _capabilities,
  });

  @override
  void applied(CaptionScene scene) {}

  @override
  void unlocked({required bool editing}) => _happened({
    'event': 'interaction_mode_changed',
    'mode': editing ? 'edit' : 'pass_through',
  });

  @override
  void moved(Rect place) => _happened({
    'event': 'window_bounds_changed',
    'source': 'user',
    'persist': true,
    'generation': _generation,
    'x': place.left,
    'y': place.top,
    'width': place.width,
    'height': place.height,
  });

  @override
  void failed(
    String reason, {
    required String phase,
    required bool ready,
    Rect? place,
  }) => _tell(ready ? 'runtime_error' : 'startup_error', {
    'failure_reason': reason,
    'startup_phase': phase,
    if (place != null)
      'evidence': {
        'startup_phase': phase,
        'target': 'desktop',
        'desktop_target': true,
        'generation': _generation,
        'canonical_bounds': [place.left, place.top, place.width, place.height],
      },
  });

  @override
  void leaving() => _tell('shutdown_ack');

  @override
  void left() => _tell('shutdown_complete');

  @override
  Future<void> close() async {
    await stdout.flush().timeout(const Duration(seconds: 1), onTimeout: () {});
    await _socket?.close().timeout(
      const Duration(seconds: 1),
      onTimeout: () {},
    );
  }
}
