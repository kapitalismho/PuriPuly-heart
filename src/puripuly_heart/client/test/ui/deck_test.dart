import 'dart:io';

import 'package:flutter/gestures.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:puripuly_client/app/model.dart';
import 'package:puripuly_client/app/shell.dart';
import 'package:puripuly_client/core/catalog.dart';
import 'package:puripuly_client/core/protocol.dart';
import 'package:puripuly_client/screens/deck.dart';
import 'package:puripuly_client/ui/fit_text.dart';

const _live = {
  'languages.source': 'ko',
  'languages.target': 'ja',
  'languages.peer_source': 'ja',
  'languages.peer_target': 'ko',
};

PresetSlot _slot(int number, {String? target, bool active = false}) =>
    PresetSlot(
      slot: number,
      alias: '',
      revision: number,
      state: target == null
          ? PresetSlotState.empty
          : active
          ? PresetSlotState.modified
          : PresetSlotState.saved,
      active: active,
      reasons: const [],
      needs: null,
      values: target == null
          ? null
          : {
              ..._live,
              'languages.target': target,
              'languages.peer_source': target,
            },
    );

Future<({AppModel app, List<int> applied})> _dashboard(
  WidgetTester tester,
  PresetsState presets,
) async {
  final dir = Directory.systemTemp.createTempSync();
  addTearDown(() => dir.deleteSync(recursive: true));
  final file = File('${dir.path}/settings.json')..writeAsStringSync('{}');
  final app = AppModel(arguments: ['--config', file.path]);
  app.core.rehearsing = true;
  app.core.catalog.value = Catalog('en');
  app.core.settings.restore(_live);
  app.core.presets.value = presets;
  app.waiting.value = false;
  final applied = <int>[];
  app.nextPreset.addListener(() {
    if (app.nextPreset.value case final slot?) {
      applied.add(slot);
    }
  });
  await tester.pumpWidget(AppWindow(model: app));
  await tester.pump(const Duration(seconds: 1));
  return (app: app, applied: applied);
}

Finder _word(String text) => find.byWidgetPredicate(
  (widget) => widget is FitText && widget.text == text,
);

Future<void> _drag(WidgetTester tester, Offset by) async {
  final press = await tester.startGesture(
    tester.getCenter(find.byType(Deck)) - by / 2,
    kind: PointerDeviceKind.mouse,
  );
  for (var step = 0; step < 10; step++) {
    await press.moveBy(by / 10);
    await tester.pump(const Duration(milliseconds: 40));
  }
  await press.up();
}

void main() {
  testWidgets('coming back from an empty preset keeps unsaved languages', (
    tester,
  ) async {
    final (app: _, :applied) = await _dashboard(
      tester,
      PresetsState(
        activeSlot: 1,
        slots: [
          _slot(1, target: 'en', active: true),
          _slot(2),
          _slot(3),
        ],
      ),
    );
    expect(_word('Japanese'), findsNWidgets(2));
    await _drag(tester, const Offset(-90, 0));
    await tester.pump(const Duration(milliseconds: 400));
    expect(find.byType(LanguageCard), findsNothing);
    await _drag(tester, const Offset(90, 0));
    await tester.pump(const Duration(milliseconds: 400));
    expect(applied, isEmpty);
    expect(_word('Japanese'), findsNWidgets(2));
    await tester.pump(const Duration(seconds: 2));
  });

  testWidgets('scrolling a touchpad over the card keeps the preset', (
    tester,
  ) async {
    final (app: _, :applied) = await _dashboard(
      tester,
      PresetsState(
        activeSlot: 1,
        slots: [
          _slot(1, target: 'ja', active: true),
          _slot(2, target: 'en'),
          _slot(3, target: 'fr'),
        ],
      ),
    );
    final fingers = await tester.createGesture(
      kind: PointerDeviceKind.trackpad,
    );
    final at = tester.getCenter(find.byType(Deck));
    await fingers.panZoomStart(at);
    for (var step = 1; step <= 10; step++) {
      await fingers.panZoomUpdate(at, pan: Offset(0, -6.0 * step));
      await tester.pump(const Duration(milliseconds: 16));
    }
    await fingers.panZoomEnd();
    await tester.pump(const Duration(seconds: 2));
    expect(applied, isEmpty);
  });

  testWidgets('the card behind names the preset it leads to', (tester) async {
    await _dashboard(
      tester,
      PresetsState(
        activeSlot: null,
        slots: [
          _slot(1),
          _slot(2, target: 'en'),
          _slot(3, target: 'fr'),
        ],
      ),
    );
    final press = await tester.startGesture(
      tester.getCenter(find.byType(Deck)),
      kind: PointerDeviceKind.mouse,
    );
    await press.moveBy(const Offset(-30, 0));
    await press.moveBy(const Offset(-60, 0));
    await tester.pump();
    expect(_word('Korean → English'), findsOneWidget);
    await press.up();
    await tester.pump(const Duration(milliseconds: 60));
    expect(_word('Korean → French'), findsNothing);
    await tester.pump(const Duration(seconds: 2));
  });
}
