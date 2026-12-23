import 'dart:async';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:puripuly_client/core/link.dart';
import 'package:puripuly_client/core/state.dart';

void main() {
  late Directory folder;
  late File settings;
  late CoreState core;
  late List<LinkPhase> phases;

  setUp(() {
    folder = Directory.systemTemp.createTempSync('puripuly-link');
    settings = File('${folder.path}/settings.json');
    final tools = File(Platform.resolvedExecutable).parent.parent.parent.parent;
    core = CoreState(
      command: [
        '${tools.path}/dart-sdk/bin/dart.exe',
        File('test/core/fake_core.dart').absolute.path,
      ],
      settingsFile: settings,
      onStopped: () {},
    );
    phases = [];
    core.phase.addListener(() => phases.add(core.phase.value));
  });

  tearDown(() async {
    await core.link.close();
    folder.deleteSync(recursive: true);
  });

  List<String> journal() =>
      File('${settings.path}.core').readAsLinesSync().toList();

  Future<void> reached(LinkPhase phase) async {
    if (core.phase.value == phase) {
      return;
    }
    final done = Completer<void>();
    void look() {
      if (core.phase.value == phase && !done.isCompleted) {
        done.complete();
      }
    }

    core.phase.addListener(look);
    await done.future.timeout(const Duration(seconds: 20));
    core.phase.removeListener(look);
  }

  test('a child without a port is spoken to over its own pipes', () async {
    unawaited(core.link.start());
    await reached(LinkPhase.ready);

    final before = core.choices.value!;
    final reply = await core.send('narrow', const {});
    expect(reply.done, isTrue);
    final after = core.choices.value!;
    expect(after.checked, isTrue);
    expect(after.fields['locale']!.applies, isFalse);
    expect(after.fields['locale']!.maxItems, isNull);
    expect(after.fields['osc.mode'], same(before.fields['osc.mode']));
    expect(after.calibration, same(before.calibration));
    expect(after.recentLanguages, ['ko']);

    await core.link.close();
    expect(journal(), ['started', 'hello', 'narrow', 'bye', 'ended']);
  });

  test('a crashed child is started again, but not for ever', () async {
    unawaited(core.link.start());
    await reached(LinkPhase.ready);
    for (var crash = 1; crash <= 3; crash++) {
      expect(await core.send('crash', const {}), same(Reply.lost));
      await reached(LinkPhase.ready);
    }
    expect(phases, [
      LinkPhase.ready,
      for (var crash = 1; crash <= 3; crash++) ...[
        LinkPhase.reconnecting,
        LinkPhase.starting,
        LinkPhase.ready,
      ],
    ]);
    expect(await core.send('crash', const {}), same(Reply.lost));
    await reached(LinkPhase.failed);
    expect(core.link.failure!.reason, 'exited');
    expect(journal().where((line) => line == 'started'), hasLength(4));
  });
}
