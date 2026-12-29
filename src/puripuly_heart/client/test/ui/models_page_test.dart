import 'dart:io';

import 'package:flutter/gestures.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:puripuly_client/app/model.dart';
import 'package:puripuly_client/app/shell.dart';
import 'package:puripuly_client/core/catalog.dart';
import 'package:puripuly_client/core/protocol.dart';
import 'package:puripuly_client/covers/models_cover.dart';
import 'package:puripuly_client/ui/kit.dart';

void main() {
  testWidgets('a long model list opens at the request, scrolls and searches', (
    tester,
  ) async {
    final dir = Directory.systemTemp.createTempSync();
    addTearDown(() => dir.deleteSync(recursive: true));
    final file = File('${dir.path}/settings.json')..writeAsStringSync('{}');
    final app = AppModel(arguments: ['--config', file.path]);
    app.core.rehearsing = true;
    app.core.catalog.value = Catalog('en');
    app.waiting.value = false;
    await tester.pumpWidget(AppWindow(model: app));
    app.nav.open(ModelsCover(model: 'model-24'));
    Future<void> settle() async {
      await tester.pump();
      await tester.pump(const Duration(seconds: 1));
      await tester.pump();
    }

    await settle();
    app.core.models.value = ModelsState(
      busy: false,
      blocked: null,
      entries: [
        for (var i = 0; i < 40; i++)
          ModelEntry(
            id: 'model-$i',
            name: 'Model $i',
            description: null,
            purpose: 'asr',
            sizeBytes: 1,
            status: 'missing',
            progressPercent: null,
            failure: null,
            requiredFiles: const [],
            canDownload: true,
            canImport: false,
            canDelete: false,
            canCancel: false,
          ),
      ],
    );
    await settle();

    Finder row(int index) => find.byWidgetPredicate(
      (widget) => widget is WordButton && widget.label == 'Model $index',
    );
    final list = find
        .ancestor(of: row(0), matching: find.byType(SingleChildScrollView))
        .first;
    final view = tester.getRect(list).inflate(1);
    void expectShown(Finder target) {
      final rect = tester.getRect(target);
      expect(view.contains(rect.topLeft), isTrue);
      expect(view.contains(rect.bottomRight), isTrue);
    }

    expectShown(row(24));
    await tester.sendEventToBinding(
      PointerScrollEvent(
        position: view.center,
        scrollDelta: const Offset(0, 5000),
      ),
    );
    await settle();
    expectShown(row(39));

    await tester.enterText(find.byType(EditableText), 'model 17');
    await settle();
    expect(row(39), findsNothing);
    expectShown(row(17));
  });
}
