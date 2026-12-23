import 'dart:async';
import 'dart:convert';
import 'dart:io';

const _contract = 17;
const _capabilities = {
  'execution_contract': {'version': 1, 'revision': 'r2'},
  'speaker_identity_presentation': {
    'version': 2,
    'policy': 'immutable_first_readable_style',
  },
};

final class CaptionFailure implements Exception {
  const CaptionFailure(this.reason);

  final String reason;
}

final class CaptionManifest {
  const CaptionManifest._({
    required this.instance,
    required this.bridge,
    required this.token,
    required this.locale,
    required this.deadline,
  });

  factory CaptionManifest.read(List<String> arguments) {
    final option = arguments.indexOf('--config');
    if (option < 0 || option + 1 >= arguments.length) {
      throw const CaptionFailure('manifest_invalid');
    }
    final int contract;
    final CaptionManifest manifest;
    try {
      final json = jsonDecode(
        File(arguments[option + 1]).readAsStringSync(),
      ) as Map<String, Object?>;
      contract = json['contract_version']! as int;
      manifest = CaptionManifest._(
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

final class CaptionBridge {
  CaptionBridge(this.manifest);

  static const generation = 1;

  final CaptionManifest? manifest;
  WebSocket? _socket;

  Future<Map<String, Object?>> open(
    void Function(Map<String, Object?> message) onMessage,
    void Function() onLost,
  ) async {
    final manifest = this.manifest!;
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
        if (first.isCompleted) {
          onMessage(message);
        } else {
          first.complete(message);
        }
      },
      onError: (_) {},
      onDone: () {
        if (first.isCompleted) {
          onLost();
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
        'runtime_generation': generation,
        'capabilities': _capabilities,
      }),
    );
    final opening = await first.future.timeout(
      manifest.deadline,
      onTimeout: () => throw const CaptionFailure('renderer_init_failed'),
    );
    return switch (opening['type']) {
      'snapshot' => opening,
      'auth_error' => throw const CaptionFailure('bridge_auth_failed'),
      _ => throw const CaptionFailure('renderer_init_failed'),
    };
  }

  void tell(String type, [Map<String, Object?> details = const {}]) {
    final event = _event(type, details);
    _send(event);
    stdout.writeln(event);
  }

  String _event(String type, Map<String, Object?> details) => jsonEncode({
    'type': type,
    'overlay_instance_id': ?manifest?.instance,
    ...details,
  });

  void _send(String event) {
    if (_socket case final socket? when socket.readyState == WebSocket.open) {
      socket.add(event);
    }
  }

  void visible() =>
      tell('desktop_first_visible', const {'generation': generation});

  void ready() => tell('overlay_ready', const {
    'runtime_generation': generation,
    'generation': generation,
    'capabilities': _capabilities,
  });

  void happened(Map<String, Object?> payload) =>
      _send(_event('overlay_event', {'payload': payload}));

  Future<void> close() async {
    await stdout.flush().timeout(const Duration(seconds: 1), onTimeout: () {});
    await _socket?.close().timeout(
      const Duration(seconds: 1),
      onTimeout: () {},
    );
  }
}
