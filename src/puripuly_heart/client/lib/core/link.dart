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

final class _Line {
  _Line(this._out, this.drop) {
    unawaited(_out.done.catchError((_) {}));
  }

  final IOSink _out;
  final void Function() drop;

  void write(ClientMessage message) =>
      _out.add(utf8.encode('${jsonEncode(message.toJson())}\n'));

  Future<void> leave() async {
    write(const Bye());
    try {
      await _out.flush();
      await _out.close();
    } on IOException {
      drop();
    }
  }
}

final class _Child {
  _Child(this.process)
    : _lines = process.stdout
          .transform(const Utf8Decoder(allowMalformed: true))
          .transform(const LineSplitter())
          .listen(null) {
    final silent = Completer<void>();
    _lines
      ..onDone(silent.complete)
      ..onError((_) {});
    over = Future.any([
      silent.future,
      process.exitCode.then(
        (_) => Future<void>.delayed(const Duration(seconds: 1)),
      ),
    ]);
  }

  final Process process;
  final StreamSubscription<String> _lines;
  late final Future<void> over;

  void hear(void Function(String line) onLine) => _lines.onData(onLine);

  void hangUp() => unawaited(process.stdin.close().catchError((_) {}));
}

final class CoreLink {
  CoreLink({
    required this.command,
    this.panel = false,
    required this.settings,
    required this.onState,
    required this.onLevels,
    required this.onPhase,
    required this.onStopped,
    required this.onNoise,
  });

  final List<String> command;
  final bool panel;
  final File settings;
  final void Function(Map<String, Object?> update) onState;
  final void Function(Levels levels) onLevels;
  final void Function(LinkPhase phase) onPhase;
  final void Function() onStopped;
  final void Function(String text) onNoise;

  static const _handOverFor = Duration(seconds: 20);
  static const _exitFor = Duration(seconds: 15);
  static const _answerFor = Duration(seconds: 60);

  final _session = [
    for (var part = 0; part < 4; part++)
      Random.secure().nextInt(1 << 32).toRadixString(16).padLeft(8, '0'),
  ].join();
  final _pending = <String, _Pending>{};
  final _restarts = <DateTime>[];
  _Child? _core;
  _Line? _line;
  _Line? _joining;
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

  Future<void> start({bool resetSettings = false}) async {
    failure = null;
    _enter(LinkPhase.starting);
    final deadline = DateTime.now().add(_handOverFor);
    while (!_closing) {
      final report = await _launch(resetSettings);
      if (_closing) {
        return;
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

  Future<LaunchReport> _launch(bool resetSettings) async {
    final Process process;
    try {
      process = await Process.start(
        command.first,
        [
          ...command.skip(1),
          '--config',
          settings.path,
          'run-headless',
          '--attended',
          if (panel) '--attach-only',
          if (resetSettings) '--reset-damaged-settings',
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
    final core = _core = _Child(process);
    process.stderr
        .transform(const Utf8Decoder(allowMalformed: true))
        .transform(const LineSplitter())
        .listen((line) {
          if (_phase != LinkPhase.ready) {
            onNoise(line);
          }
        }, onError: (_) {});
    final first = Completer<LaunchReport>();
    core.hear((line) {
      if (first.isCompleted) {
        return;
      }
      try {
        if (jsonDecode(line) case final Map<String, Object?> json) {
          first.complete(LaunchReport.fromJson(json));
        }
      } on FormatException {
        return;
      }
    });
    unawaited(
      core.over.then((_) {
        if (!first.isCompleted) {
          first.complete(
            const LaunchReport(
              state: LaunchReportState.failed,
              protocol: protocolVersion,
              reason: 'exited',
            ),
          );
        }
      }),
    );
    unawaited(
      process.exitCode.then((_) {
        if (identical(_core, core)) {
          _core = null;
        }
      }),
    );
    final report = await first.future.timeout(
      _answerFor,
      onTimeout: () {
        process.kill();
        return const LaunchReport(
          state: LaunchReportState.failed,
          protocol: protocolVersion,
          reason: 'silent',
        );
      },
    );
    if (_closing) {
      core.hangUp();
    }
    return report;
  }

  Future<bool> _connect() {
    final core = _core;
    if (core == null) {
      return Future.value(false);
    }
    final joined = Completer<bool>();
    final line = _Line(core.process.stdin, core.process.kill);
    core.hear((text) => _receive(line, text, joined));
    unawaited(core.over.then((_) => _dropped(line, joined)));
    _version = null;
    _joining = line;
    line.write(
      Hello(
        protocol: protocolVersion,
        client: const ClientInfo(name: 'app', version: '1'),
        attend: !panel,
        feeds: _feeds.toList(),
      ),
    );
    return joined.future;
  }

  void refresh() => _line?.write(const Sync());

  void _receive(_Line line, String text, Completer<bool> joined) {
    final json = jsonDecode(text) as Map<String, Object?>;
    switch (json['type']) {
      case 'welcome':
        _line = line;
        _joining = null;
        if (!joined.isCompleted) {
          joined.complete(true);
        }
      case 'state':
        final previous = json['previous'] as int?;
        if (previous != null && previous != _version) {
          line.write(const Sync());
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
        line.drop();
    }
  }

  void _dropped(_Line line, Completer<bool> joined) {
    if (!joined.isCompleted) {
      _joining = null;
      joined.complete(false);
      return;
    }
    if (!identical(_line, line)) {
      return;
    }
    _line = null;
    if (!_closing) {
      unawaited(_recover());
    }
  }

  Future<void> _recover() async {
    _enter(LinkPhase.reconnecting);
    _core?.process.kill();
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
    final line = _line;
    if (line == null) {
      return;
    }
    if (!pending.sent) {
      pending
        ..sent = true
        ..sentRevision = pending.revision?.call();
    }
    line.write(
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
    _line?.write(Cancel(id: id));
  }

  void watch(Set<Feed> feeds) {
    _feeds = feeds;
    (_line ?? _joining)?.write(Watch(feeds: feeds.toList()));
  }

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
    final core = _core;
    final left = (_line ?? _joining)?.leave();
    if (core == null) {
      await left?.timeout(_exitFor, onTimeout: () {});
      return;
    }
    if (left == null) {
      core.hangUp();
    }
    await core.process.exitCode.timeout(
      _exitFor,
      onTimeout: () {
        core.process.kill();
        return -1;
      },
    );
  }
}
