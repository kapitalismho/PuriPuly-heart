import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:math';

import 'protocol.dart';

enum LinkPhase { starting, ready, reconnecting, failed, closed }

final class LinkFailure {
  const LinkFailure(this.reason, [this.diagnosticId]);

  final String reason;
  final String? diagnosticId;
}

final class Reply {
  const Reply({this.operation, this.result, this.refusal});

  static const lost = Reply();
  static const rehearsed = Reply(
    operation: Operation(
      id: '',
      command: '',
      status: OperationStatus.cancelled,
      progressPercent: null,
      code: null,
      message: null,
      field: null,
      needs: null,
      diagnosticId: null,
    ),
  );

  final Operation? operation;
  final Map<String, Object?>? result;
  final RefusalErrorCode? refusal;

  bool get done => switch (operation?.status) {
    OperationStatus.applied ||
    OperationStatus.noop ||
    OperationStatus.degraded => true,
    _ => false,
  };
}

final class _Pending {
  _Pending(this.name, this.arguments, this.revision);

  final String name;
  final Map<String, Object?> arguments;
  final int? Function()? revision;
  final reply = Completer<Reply>();
  int? sentRevision;
  bool sent = false;
}

final class CoreLink {
  CoreLink({
    required this.command,
    required this.settings,
    required this.onState,
    required this.onLevels,
    required this.onPhase,
    required this.onStopped,
    required this.onNoise,
  });

  final List<String> command;
  final File settings;
  final void Function(Map<String, Object?> update) onState;
  final void Function(Levels levels) onLevels;
  final void Function(LinkPhase phase) onPhase;
  final void Function() onStopped;
  final void Function(String text) onNoise;

  static const _reconnectFor = Duration(seconds: 3);
  static const _handOverFor = Duration(seconds: 20);
  static const _exitFor = Duration(seconds: 15);
  static const _answerFor = Duration(seconds: 60);

  final _session = [
    for (var part = 0; part < 4; part++)
      Random.secure().nextInt(1 << 32).toRadixString(16).padLeft(8, '0'),
  ].join();
  final _pending = <String, _Pending>{};
  final _restarts = <DateTime>[];
  Process? _core;
  Socket? _socket;
  Socket? _joining;
  LaunchReport? _endpoint;
  Future<bool>? _ended;
  LinkPhase _phase = LinkPhase.starting;
  LinkFailure? failure;
  Set<Feed> _feeds = {Feed.conversation, Feed.chat};
  int _next = 0;
  int? _version;
  bool _closing = false;

  LinkPhase get phase => _phase;

  void _enter(LinkPhase phase) {
    if (_phase != phase) {
      _phase = phase;
      onPhase(phase);
    }
  }

  Future<void> start() async {
    failure = null;
    _enter(LinkPhase.starting);
    final deadline = DateTime.now().add(_handOverFor);
    while (!_closing) {
      final report = await _launch();
      if (_closing) {
        return _leave(report);
      }
      if (report.state == LaunchReportState.failed) {
        if (report.reason == 'busy' && DateTime.now().isBefore(deadline)) {
          await Future<void>.delayed(const Duration(milliseconds: 400));
          continue;
        }
        return _fail(
          LinkFailure(report.reason ?? 'unknown', report.diagnosticId),
        );
      }
      if (report.protocol != protocolVersion) {
        return _fail(const LinkFailure('incompatible'));
      }
      if (report.state == LaunchReportState.running) {
        _ended = null;
      }
      _endpoint = report;
      if (await _connect()) {
        return;
      }
      if (_closing) {
        return;
      }
      if (DateTime.now().isAfter(deadline)) {
        return _fail(const LinkFailure('unreachable'));
      }
      await Future<void>.delayed(const Duration(milliseconds: 400));
    }
  }

  void _fail(LinkFailure reason) {
    failure = reason;
    _dropPending();
    _enter(LinkPhase.failed);
  }

  Future<LaunchReport> _launch() async {
    final Process core;
    try {
      core = await Process.start(
        command.first,
        [
          ...command.skip(1),
          '--config',
          settings.path,
          'run-headless',
          '--attended',
        ],
        environment: {'PURIPULY_HEART_WINDOW': Platform.resolvedExecutable},
      );
    } on ProcessException {
      return const LaunchReport(
        state: LaunchReportState.failed,
        protocol: protocolVersion,
        reason: 'missing',
      );
    }
    _core = core;
    unawaited(core.stdin.close().catchError((_) {}));
    core.stderr
        .transform(const Utf8Decoder(allowMalformed: true))
        .transform(const LineSplitter())
        .listen((line) {
          if (_phase != LinkPhase.ready) {
            onNoise(line);
          }
        }, onError: (_) {});
    final first = Completer<LaunchReport>();
    core.stdout
        .transform(utf8.decoder)
        .transform(const LineSplitter())
        .listen(
          (line) {
            if (first.isCompleted) {
              return;
            }
            try {
              first.complete(
                LaunchReport.fromJson(
                  (jsonDecode(line) as Map).cast<String, Object?>(),
                ),
              );
            } on FormatException {
              return;
            }
          },
          onDone: () {
            if (!first.isCompleted) {
              first.complete(
                const LaunchReport(
                  state: LaunchReportState.failed,
                  protocol: protocolVersion,
                  reason: 'exited',
                ),
              );
            }
          },
          onError: (_) {},
        );
    _ended = core.exitCode.then((_) {
      if (identical(_core, core)) {
        _core = null;
      }
      return false;
    });
    return first.future.timeout(
      _answerFor,
      onTimeout: () {
        core.kill();
        return const LaunchReport(
          state: LaunchReportState.failed,
          protocol: protocolVersion,
          reason: 'silent',
        );
      },
    );
  }

  Future<bool> _connect() async {
    final endpoint = _endpoint!;
    final Socket socket;
    try {
      socket = await Socket.connect(
        InternetAddress.loopbackIPv4,
        endpoint.port!,
        timeout: const Duration(seconds: 2),
      );
    } on SocketException {
      return false;
    }
    if (_closing) {
      socket.destroy();
      return false;
    }
    socket.setOption(SocketOption.tcpNoDelay, true);
    final joined = Completer<bool>();
    _version = null;
    socket
        .cast<List<int>>()
        .transform(utf8.decoder)
        .transform(const LineSplitter())
        .listen(
          (line) => _receive(socket, line, joined),
          onDone: () => _dropped(socket, joined),
          onError: (_) => _dropped(socket, joined),
          cancelOnError: true,
        );
    unawaited(socket.done.catchError((_) {}));
    _joining = socket;
    _write(socket, _hello(endpoint));
    return joined.future;
  }

  void refresh() {
    if (_socket case final socket?) {
      _write(socket, const Sync());
    }
  }

  void _write(Socket socket, ClientMessage message) =>
      socket.write('${jsonEncode(message.toJson())}\n');

  void _receive(Socket socket, String line, Completer<bool> joined) {
    final json = jsonDecode(line) as Map<String, Object?>;
    switch (json['type']) {
      case 'welcome':
        _socket = socket;
        _joining = null;
        if (!joined.isCompleted) {
          joined.complete(true);
        }
      case 'state':
        final previous = json['previous'] as int?;
        if (previous != null && previous != _version) {
          _write(socket, const Sync());
          return;
        }
        _version = json['version'] as int;
        onState(json);
        if (_phase != LinkPhase.ready) {
          _enter(LinkPhase.ready);
          _resend();
        }
      case 'levels':
        onLevels(Levels.fromJson(json));
      case 'finished':
        final finished = Finished.fromJson(json);
        _pending
            .remove(finished.id)
            ?.reply
            .complete(
              Reply(operation: finished.operation, result: finished.result),
            );
      case 'refused':
        final refused = Refused.fromJson(json);
        _pending
            .remove(refused.id)
            ?.reply
            .complete(Reply(refusal: refused.error.code));
      case 'closing':
        if (Closing.fromJson(json).reason == ClosingReason.stopping) {
          _closing = true;
          _dropPending();
          onStopped();
        }
      case 'error':
        socket.destroy();
    }
  }

  void _dropped(Socket socket, Completer<bool> joined) {
    socket.destroy();
    if (!joined.isCompleted) {
      _joining = null;
      joined.complete(false);
      return;
    }
    if (!identical(_socket, socket)) {
      return;
    }
    _socket = null;
    if (!_closing) {
      unawaited(_recover());
    }
  }

  Future<void> _recover() async {
    _enter(LinkPhase.reconnecting);
    final deadline = DateTime.now().add(_reconnectFor);
    while (!_closing && DateTime.now().isBefore(deadline)) {
      if (await Future.any([_connect(), ?_ended])) {
        return;
      }
      if (_core == null) {
        break;
      }
      await Future<void>.delayed(const Duration(milliseconds: 250));
    }
    if (_closing) {
      return;
    }
    _core?.kill();
    _core = null;
    _dropPending(sentOnly: true);
    final now = DateTime.now();
    _restarts
      ..removeWhere((at) => now.difference(at) > const Duration(minutes: 1))
      ..add(now);
    if (_restarts.length > 3) {
      return _fail(const LinkFailure('exited'));
    }
    await start();
  }

  void _dropPending({bool sentOnly = false}) {
    final lost = [
      for (final MapEntry(:key, :value) in _pending.entries)
        if (value.sent || !sentOnly) key,
    ];
    for (final id in lost) {
      _pending.remove(id)!.reply.complete(Reply.lost);
    }
  }

  void _resend() {
    for (final MapEntry(:key, :value) in _pending.entries.toList()) {
      _send(key, value);
    }
  }

  void _send(String id, _Pending pending) {
    final socket = _socket;
    if (socket == null) {
      return;
    }
    if (!pending.sent) {
      pending
        ..sent = true
        ..sentRevision = pending.revision?.call();
    }
    _write(
      socket,
      Command(
        id: id,
        name: pending.name,
        arguments: pending.arguments,
        revision: pending.sentRevision,
      ),
    );
  }

  Future<Reply> run(
    String name,
    Map<String, Object?> arguments, {
    int? Function()? revision,
    void Function(String id)? started,
  }) {
    if (_phase == LinkPhase.failed || _phase == LinkPhase.closed) {
      return Future.value(Reply.lost);
    }
    final id = '$_session-${_next++}';
    final pending = _Pending(name, arguments, revision);
    _pending[id] = pending;
    started?.call(id);
    if (_phase == LinkPhase.ready) {
      _send(id, pending);
    }
    return pending.reply.future;
  }

  void cancel(String id) {
    final socket = _socket;
    if (socket != null) {
      _write(socket, Cancel(id: id));
    }
  }

  void watch(Set<Feed> feeds) {
    _feeds = feeds;
    final socket = _socket ?? _joining;
    if (socket != null) {
      _write(socket, Watch(feeds: feeds.toList()));
    }
  }

  Future<void> _leave(LaunchReport report) async {
    if (report.port == null) {
      return;
    }
    try {
      final socket = await Socket.connect(
        InternetAddress.loopbackIPv4,
        report.port!,
        timeout: const Duration(seconds: 2),
      );
      _write(socket, _hello(report));
      _write(socket, const Bye());
      await socket.flush();
      await socket.close();
    } on SocketException {
      return;
    }
  }

  Hello _hello(LaunchReport endpoint, {bool attend = true}) => Hello(
    protocol: protocolVersion,
    token: endpoint.token!,
    instanceId: endpoint.instanceId!,
    client: const ClientInfo(name: 'app', version: '1'),
    attend: attend,
    feeds: _feeds.toList(),
  );

  static const _saving = {
    'settings',
    'presets',
    'languages',
    'credentials',
    'prompt',
  };

  bool get saving => _pending.values.any(_saves);

  static bool _saves(_Pending pending) =>
      _saving.contains(pending.name.split('.').first);

  Future<void> settled(Duration patience) async {
    final deadline = DateTime.now().add(patience);
    while (true) {
      final saving = [
        for (final pending in _pending.values)
          if (_saves(pending)) pending.reply.future,
      ];
      final left = deadline.difference(DateTime.now());
      if (saving.isEmpty ||
          left.isNegative ||
          _phase == LinkPhase.failed ||
          _phase == LinkPhase.closed) {
        return;
      }
      await Future.any([Future.wait(saving), Future<void>.delayed(left)]);
      await Future<void>.delayed(Duration.zero);
    }
  }

  Future<void> close() async {
    _closing = true;
    _dropPending();
    _phase = LinkPhase.closed;
    final socket = _socket ?? _joining;
    final core = _core;
    if (socket != null) {
      _write(socket, const Bye());
      try {
        await socket.flush();
        await socket.close();
      } on SocketException {
        socket.destroy();
      }
    }
    if (core != null) {
      await _gone(core);
    }
  }

  Future<void> _gone(Process core) async {
    var gone = false;
    final exit = core.exitCode.then((_) => gone = true);
    final deadline = DateTime.now().add(_exitFor);
    while (!gone && DateTime.now().isBefore(deadline)) {
      await exit.timeout(const Duration(seconds: 2), onTimeout: () => false);
      if (!gone && await _serving()) {
        return;
      }
    }
    if (!gone) {
      core.kill();
    }
  }

  Future<bool> _serving() async {
    final endpoint = _endpoint;
    if (endpoint == null) {
      return false;
    }
    Socket? socket;
    try {
      socket = await Socket.connect(
        InternetAddress.loopbackIPv4,
        endpoint.port!,
        timeout: const Duration(seconds: 1),
      );
      unawaited(socket.done.catchError((_) {}));
      _write(socket, _hello(endpoint, attend: false));
      final first = await socket
          .cast<List<int>>()
          .transform(utf8.decoder)
          .transform(const LineSplitter())
          .first
          .timeout(const Duration(seconds: 1));
      return (jsonDecode(first) as Map)['type'] == 'welcome';
    } on Exception {
      return false;
    } on StateError {
      return false;
    } finally {
      socket?.destroy();
    }
  }
}
