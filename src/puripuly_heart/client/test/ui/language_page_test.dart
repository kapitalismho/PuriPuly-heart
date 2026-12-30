import 'dart:io';

import 'package:flutter/gestures.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:puripuly_client/app/model.dart';
import 'package:puripuly_client/app/shell.dart';
import 'package:puripuly_client/core/catalog.dart';
import 'package:puripuly_client/core/protocol.dart';
import 'package:puripuly_client/covers/language_cover.dart';
import 'package:puripuly_client/ui/glide.dart';
import 'package:puripuly_client/ui/kit.dart';

void main() {
  for (final (mode, query, count) in [
    ('wheel', 'e', 16),
    ('keyboard', 'a', 19),
  ]) {
    testWidgets('language pagination: $mode, $count results', (tester) async {
      final dir = Directory.systemTemp.createTempSync();
      addTearDown(() => dir.deleteSync(recursive: true));
      final file = File('${dir.path}/settings.json')..writeAsStringSync('{}');
      final app = AppModel(arguments: ['--config', file.path]);
      app.core.rehearsing = true;
      app.core.catalog.value = Catalog('en');
      app.core.settings.restore({
        'languages.source': 'zh-CN',
        'languages.target': 'en',
        'languages.peer_source': 'en',
        'languages.peer_target': 'zh-CN',
      });
      app.core.choices.value = ChoicesState(
        checked: true,
        fields: {
          'languages.source': FieldRule(
            applies: true,
            options: [
              for (final code in app.text.languages)
                if (!const {'ar', 'bg', 'ca', 'sk'}.contains(code))
                  Option(value: code, selectable: true, available: true),
            ],
          ),
        },
        calibration: const CalibrationChoices(
          anchors: [],
          distance: NumberRange(minimum: 0, maximum: 1),
          offsetStep: 1,
          textScales: [],
        ),
        gpuDiscovered: false,
        recentLanguages: [],
      );
      app.waiting.value = false;
      await tester.pumpWidget(AppWindow(model: app));
      app.nav.open(LanguageCover('languages.source'));
      Future<void> settle() async {
        await tester.pump();
        await tester.pump(const Duration(seconds: 1));
        await tester.pump();
      }

      await settle();
      final grid = find.byType(GridView);
      LeafController getPages() =>
          tester.widget<GridView>(grid).controller! as LeafController;
      Future<void> next() async {
        await tester.sendKeyEvent(LogicalKeyboardKey.pageDown);
        await settle();
      }

      Future<void> back() async {
        await tester.sendKeyEvent(LogicalKeyboardKey.pageUp);
        await settle();
      }

      Future<void> wheel() async {
        await tester.sendEventToBinding(
          PointerScrollEvent(
            position: tester.getCenter(grid),
            scrollDelta: const Offset(0, 120),
          ),
        );
        await settle();
      }

      await next();
      final original = getPages().step;
      expect(getPages().offset, original);
      await back();
      expect(getPages().offset, 0);
      await next();
      await next();
      expect(getPages().offset, 2 * original);
      await tester.enterText(find.byType(EditableText), query);
      await settle();
      expect(
        tester.widget<GridView>(grid).childrenDelegate.estimatedChildCount,
        count,
      );
      expect(getPages().offset, 0);
      for (var page = 1; page * 9 < count; page++) {
        await (mode == 'wheel' ? wheel() : next());
        expect(getPages().offset, page * original);
      }
      expect(
        find
            .byWidgetPredicate((w) => w is KeyCap && w.label == 'Vietnamese')
            .hitTestable(),
        findsOneWidget,
      );
      if (mode == 'keyboard') {
        await tester.tap(
          find.byWidgetPredicate(
            (widget) =>
                widget is WordButton &&
                widget.label == app.text('search.clear'),
          ),
        );
      } else {
        await tester.enterText(find.byType(EditableText), '');
      }
      await settle();
      expect(getPages().offset, 0);
      await next();
      expect(getPages().offset, original);
      await tester.enterText(find.byType(EditableText), 'an');
      await settle();
      await next();
      var picked = false;
      app.core.settings.addListener(() {
        if (app.core.settings['languages.source'] == 'uk') picked = true;
      });
      await tester.tap(
        find.byWidgetPredicate((w) => w is KeyCap && w.label == 'Ukrainian'),
      );
      await settle();
      expect(picked, isTrue);
      expect(app.nav.covers, isEmpty);
    });
  }
}
