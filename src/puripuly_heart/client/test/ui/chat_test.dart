import 'dart:io';

import 'package:flutter/gestures.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:puripuly_client/app/model.dart';
import 'package:puripuly_client/app/nav.dart';
import 'package:puripuly_client/app/shell.dart';
import 'package:puripuly_client/core/catalog.dart';
import 'package:puripuly_client/core/protocol.dart';
import 'package:puripuly_client/ui/kit.dart';
import 'package:puripuly_client/ui/list_bar.dart';

ConversationEntry _spoken(int number) => ConversationEntry(
  id: 'said$number',
  time: '2026-12-30T00:00:00+00:00',
  channel: ConversationEntryChannel.self,
  origin: null,
  active: false,
  source: [
    ConversationText(
      text: 'spoken $number',
      language: 'en',
      readings: null,
      readingsPending: false,
    ),
  ],
  translations: const [],
  failed: false,
);

void _say(AppModel app, int from, int to) {
  app.core.conversation.update(
    reset: false,
    drop: const [],
    put: {
      for (var number = from; number < to; number++)
        'said$number': _spoken(number),
    },
    order: null,
  );
  app.core.chatMessages.update(
    reset: false,
    drop: const [],
    put: {
      for (var number = from; number < to; number++)
        'asked$number': ChatMessage(
          id: 'asked$number',
          kind: ChatMessageKind.user,
          archived: false,
          greets: false,
          lines: ['asked $number'],
          message: null,
          status: const [],
        ),
    },
    order: null,
  );
}

Future<AppModel> _chat(WidgetTester tester, Talk talk, int lines) async {
  final dir = Directory.systemTemp.createTempSync();
  addTearDown(() => dir.deleteSync(recursive: true));
  final file = File('${dir.path}/settings.json')..writeAsStringSync('{}');
  final app = AppModel(arguments: ['--config', file.path]);
  app.core.rehearsing = true;
  app.core.catalog.value = Catalog('en');
  app.core.chat.value = const ChatState(
    enabled: true,
    unavailable: null,
    busy: false,
    status: null,
    reply: null,
    cards: [],
    dictation: ChatDictation(active: false, text: ''),
  );
  _say(app, 0, lines);
  app.waiting.value = false;
  await tester.pumpWidget(AppWindow(model: app));
  app.nav
    ..setTalk(talk)
    ..go(Place.chat);
  await tester.pump();
  await tester.pump(const Duration(seconds: 3));
  return app;
}

ScrollPosition _list(WidgetTester tester) => tester
    .stateList<ScrollableState>(
      find.descendant(
        of: find.byType(ListBar),
        matching: find.byType(Scrollable),
      ),
    )
    .firstWhere((list) => list.position.axis == Axis.vertical)
    .position;

Future<void> _wheel(WidgetTester tester, Offset at, double by) async {
  await tester.sendEventToBinding(
    PointerScrollEvent(
      position: at,
      scrollDelta: Offset(0, by) / tester.view.devicePixelRatio,
    ),
  );
  await tester.pump();
}

Future<void> _roll(WidgetTester tester, Offset at, double by) async {
  await tester.pump(const Duration(milliseconds: 700));
  await _wheel(tester, at, by);
  await tester.pump(const Duration(seconds: 1));
  await tester.pump(const Duration(seconds: 1));
}

Future<void> _swipe(WidgetTester tester, Offset at, double by) async {
  await tester.pump(const Duration(milliseconds: 700));
  final fingers = await tester.createGesture(kind: PointerDeviceKind.trackpad);
  await fingers.panZoomStart(at);
  for (var step = 1; step <= 10; step++) {
    await fingers.panZoomUpdate(at, pan: Offset(0, by * step / 10));
    await tester.pump(const Duration(milliseconds: 16));
  }
  await fingers.panZoomEnd();
  await tester.pump(const Duration(seconds: 1));
  await tester.pump(const Duration(seconds: 1));
}

void main() {
  for (final talk in Talk.values) {
    testWidgets('the wheel moves the ${talk.name} from the whole panel', (
      tester,
    ) async {
      final app = await _chat(tester, talk, 60);
      final list = tester.getRect(find.byType(ListBar));
      final entry = tester.getRect(find.byType(Entry));
      var before = _list(tester).pixels;
      for (final at in [
        list.center,
        list.centerLeft + const Offset(4, 0),
        list.centerRight - const Offset(4, 0),
        entry.center,
        Offset(list.center.dx, entry.bottom + 6),
      ]) {
        await tester.sendEventToBinding(
          PointerScrollEvent(
            position: at,
            scrollDelta: const Offset(0, -100) / tester.view.devicePixelRatio,
          ),
        );
        await tester.pump();
        await tester.pump(const Duration(seconds: 1));
        expect(_list(tester).pixels, closeTo(before + 100, .5));
        expect(app.nav.place, Place.chat);
        before = _list(tester).pixels;
      }
    });

    testWidgets('dragging the bar of the ${talk.name} reaches both ends', (
      tester,
    ) async {
      final app = await _chat(tester, talk, 60);
      final bar = tester.getRect(find.byType(ListBar));
      final press = await tester.startGesture(
        bar.bottomRight - const Offset(8, 8),
        kind: PointerDeviceKind.mouse,
      );
      await press.moveBy(Offset(0, -bar.height / 2));
      await tester.pump(const Duration(milliseconds: 500));
      final position = _list(tester);
      double share() =>
          (position.pixels - position.minScrollExtent) /
          (position.maxScrollExtent - position.minScrollExtent);
      final halfway = share();
      expect(halfway, inExclusiveRange(.3, .8));
      _say(app, 60, 61);
      await tester.pump();
      await press.moveBy(const Offset(0, -1));
      await tester.pump();
      expect(share(), closeTo(halfway, .05));
      await press.moveBy(Offset(0, -bar.height));
      await tester.pump();
      expect(position.pixels, position.maxScrollExtent);
      expect(app.chatOldest, isTrue);
      for (var step = 0; step < 4; step++) {
        await press.moveBy(Offset(0, bar.height / 2));
        await tester.pump();
      }
      expect(position.pixels, closeTo(position.minScrollExtent, 1));
      await press.up();
      await tester.pump(const Duration(seconds: 1));
      expect(app.chatNewest, isTrue);
      expect(app.nav.place, Place.chat);
    });
  }

  for (final talk in Talk.values) {
    testWidgets('only the tiles leave a long ${talk.name}', (tester) async {
      final app = await _chat(tester, talk, 60);
      final panel = tester.getRect(find.byType(ListBar));
      final entry = tester.getCenter(find.byType(Entry));
      for (final end in [1.0, -1.0]) {
        final position = _list(tester);
        position.jumpTo(
          end > 0 ? position.minScrollExtent : position.maxScrollExtent,
        );
        await tester.pump(const Duration(seconds: 1));
        for (final at in [panel.center, entry]) {
          await _roll(tester, at, end * 100);
          await _swipe(tester, at, end * -90);
          expect(app.nav.place, Place.chat);
        }
      }
      await _roll(tester, panel.centerLeft - const Offset(200, 0), -100);
      expect(app.nav.place, Place.dash);
    });
  }

  for (final (name, leave) in [
    ('wheel', (WidgetTester tester, Offset at) => _roll(tester, at, 100)),
    ('touchpad', (WidgetTester tester, Offset at) => _swipe(tester, at, -90)),
  ]) {
    testWidgets('the $name leaves a short talk from its panel', (tester) async {
      final app = await _chat(tester, Talk.history, 1);
      await leave(tester, tester.getCenter(find.byType(ListBar)));
      expect(app.nav.place, Place.dash);
    });
  }

  testWidgets('a roll that moves the talk does not go on to leave it', (
    tester,
  ) async {
    final app = await _chat(tester, Talk.history, 60);
    final position = _list(tester);
    position.jumpTo(position.maxScrollExtent - 50);
    await tester.pump(const Duration(seconds: 1));
    final panel = tester.getRect(find.byType(ListBar));
    final outside = panel.centerLeft - const Offset(200, 0);
    await _wheel(tester, panel.center, -100);
    await tester.pump(const Duration(milliseconds: 300));
    expect(app.chatOldest, isTrue);
    await tester.pump(const Duration(milliseconds: 300));
    for (var step = 0; step < 3; step++) {
      await _wheel(tester, outside, -100);
      await tester.pump(const Duration(milliseconds: 300));
      expect(app.nav.place, Place.chat);
    }
    await tester.pump(const Duration(milliseconds: 100));
    await _wheel(tester, outside, -100);
    await tester.pump(const Duration(seconds: 1));
    expect(app.nav.place, Place.dash);
  });

  testWidgets('a roll that leaves the talk does not go on to return', (
    tester,
  ) async {
    final app = await _chat(tester, Talk.history, 1);
    final panel = tester.getRect(find.byType(ListBar));
    final outside = panel.centerLeft - const Offset(200, 0);
    await _wheel(tester, outside, 100);
    await tester.pump(const Duration(milliseconds: 300));
    expect(app.nav.place, Place.dash);
    await tester.pump(const Duration(milliseconds: 300));
    for (var step = 0; step < 2; step++) {
      await _wheel(tester, outside, 100);
      await tester.pump(const Duration(milliseconds: 300));
      expect(app.nav.place, Place.dash);
    }
    await tester.pump(const Duration(milliseconds: 100));
    await _wheel(tester, outside, 100);
    await tester.pump(const Duration(seconds: 1));
    expect(app.nav.place, Place.chat);
  });

  testWidgets('a short talk has no bar', (tester) async {
    await _chat(tester, Talk.history, 1);
    expect(
      find.descendant(
        of: find.byType(ListBar),
        matching: find.byWidgetPredicate(
          (widget) => widget is Positioned && widget.width == ListBar.width,
        ),
      ),
      findsNothing,
    );
  });
}
