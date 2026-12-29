import 'package:flutter/gestures.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:puripuly_client/covers/language_cover.dart';
import 'package:puripuly_client/ui/glide.dart';

void main() {
  for (final count in [16, 19]) {
    testWidgets(
      'language grid pages by wheel and keyboard with $count entries',
      (tester) async {
        final pages = LeafController(step: 534);
        addTearDown(pages.dispose);
        int? selected;
        await tester.pumpWidget(
          Directionality(
            textDirection: TextDirection.ltr,
            child: Focus(
              autofocus: true,
              onKeyEvent: (_, event) {
                if (event is KeyDownEvent) {
                  pages.turn(
                    event.logicalKey == LogicalKeyboardKey.pageDown ? 1 : -1,
                  );
                }
                return KeyEventResult.handled;
              },
              child: Listener(
                onPointerSignal: (event) {
                  if (event is PointerScrollEvent) {
                    GestureBinding.instance.pointerSignalResolver.register(
                      event,
                      (_) => pages.turn(event.scrollDelta.dy.sign.toInt()),
                    );
                  }
                },
                child: languageGrid(
                  controller: pages,
                  height: 600,
                  count: count,
                  itemBuilder: (_, i) => GestureDetector(
                    onTap: () => selected = i,
                    child: Center(child: Text('item $i')),
                  ),
                ),
              ),
            ),
          ),
        );
        await tester.sendEventToBinding(
          const PointerScrollEvent(
            position: Offset(200, 200),
            scrollDelta: Offset(0, 120),
          ),
        );
        await tester.pumpAndSettle();
        expect(pages.offset, pages.step);
        await tester.sendKeyEvent(LogicalKeyboardKey.pageUp);
        await tester.pumpAndSettle();
        expect(pages.offset, 0);
        for (var i = 9; i < count; i += 9) {
          await tester.sendKeyEvent(LogicalKeyboardKey.pageDown);
          await tester.pumpAndSettle();
        }
        await tester.tap(find.text('item ${count - 1}'));
        await tester.pump();
        expect(selected, count - 1);
      },
    );
  }
}
