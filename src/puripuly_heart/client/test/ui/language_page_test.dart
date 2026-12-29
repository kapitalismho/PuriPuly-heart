import 'dart:io';

import 'package:flutter/gestures.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:puripuly_client/app/model.dart';
import 'package:puripuly_client/app/shell.dart';
import 'package:puripuly_client/core/catalog.dart';
import 'package:puripuly_client/core/protocol.dart';
import 'package:puripuly_client/core/tinyasr.dart';
import 'package:puripuly_client/covers/language_cover.dart';
import 'package:puripuly_client/ui/glide.dart';
import 'package:puripuly_client/ui/kit.dart';

void main() {
  for (final mode in ['wheel', 'keyboard', 'banner', 'local_cpu_auto']) {
    testWidgets('language pagination: $mode', (tester) async {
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
        'recognition.self': mode == 'local_cpu_auto' ? mode : 'local_tinyasr',
      });
      app.core.choices.value = ChoicesState(
        checked: true,
        fields: {
          'languages.source': FieldRule(
            applies: true,
            options: [
              for (final code in tinyAsrPackLanguages.values.expand((p) => p))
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

      if (mode == 'local_cpu_auto') {
        await wheel();
      } else {
        await next();
      }
      final original = getPages().step;
      expect(getPages().offset, original);
      if (mode == 'local_cpu_auto') {
        expect(find.byType(EditableText), findsNothing);
        await back();
        expect(getPages().offset, 0);
        return;
      }
      if (mode == 'banner') {
        ModelsState models(String status) => ModelsState(
          busy: false,
          blocked: null,
          entries: [
            ModelEntry(
              id: 'tinyasr-zh',
              name: 'Chinese',
              description: null,
              purpose: 'asr',
              sizeBytes: 1,
              status: status,
              progressPercent: null,
              failure: null,
              requiredFiles: [],
              canDownload: true,
              canImport: false,
              canDelete: false,
              canCancel: false,
            ),
          ],
        );
        app.core.models.value = models('missing');
        await settle();
        expect(getPages().step, lessThan(original));
        expect(getPages().offset, getPages().step);
        await next();
        expect(getPages().offset, 2 * getPages().step);
        app.core.models.value = models('installed');
        await settle();
        expect(getPages().step, original);
        expect(getPages().offset, 2 * original);
        await back();
        expect(getPages().offset, original);
        return;
      }
      await next();
      expect(getPages().offset, 2 * original);
      await tester.enterText(find.byType(EditableText), 'an');
      await settle();
      expect(
        tester.widget<GridView>(grid).childrenDelegate.estimatedChildCount,
        16,
      );
      expect(getPages().offset, 0);
      if (mode == 'wheel') {
        await wheel();
      } else {
        await next();
      }
      expect(getPages().offset, original);
      var picked = false;
      app.core.settings.addListener(() {
        if (app.core.settings['languages.source'] == 'uk') picked = true;
      });
      final last = find.byWidgetPredicate(
        (w) => w is KeyCap && w.label == 'Ukrainian',
      );
      await tester.tap(last);
      await settle();
      expect(picked, isTrue);
      if (mode == 'keyboard') {
        await tester.tap(
          find.byWidgetPredicate(
            (widget) =>
                widget is WordButton &&
                widget.label == app.text('model_assets.action.cancel'),
          ),
        );
      } else {
        await tester.enterText(find.byType(EditableText), '');
      }
      await settle();
      expect(getPages().offset, 0);
      await next();
      expect(getPages().offset, original);
    });
  }
}
