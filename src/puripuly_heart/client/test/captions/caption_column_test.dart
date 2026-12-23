import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:puripuly_client/captions/caption_column.dart';
import 'package:puripuly_client/captions/caption_fade.dart';

class _Scene {
  _Scene(this.tester);
  final WidgetTester tester;
  final viewport = find.byType(CaptionColumn);
  Finder card(int i) =>
      find.descendant(of: viewport, matching: find.byType(CaptionFade)).at(i);
  double top(int i) =>
      tester.getTopLeft(card(i)).dy - tester.getTopLeft(viewport).dy;
  double alpha(int i) => tester.widget<CaptionFade>(card(i)).opacity;
  Future<void> advance(int ms) => tester.pump(Duration(milliseconds: ms));

  Future<void> mount(List<CaptionTurn> turns) async {
    await show(turns);
    await tester.pumpAndSettle();
  }

  Future<void> show(List<CaptionTurn> turns, {int epoch = 0}) {
    const size = Size(400, 190);
    return tester.pumpWidget(
      Directionality(
        textDirection: TextDirection.ltr,
        child: Center(
          child: SizedBox.fromSize(
            size: size,
            child: CaptionColumn(
              epoch: epoch,
              size: size,
              gap: 10,
              turns: turns,
              cards: [
                for (var i = 0; i < 2; i++)
                  const RepaintBoundary(
                    child: ColoredBox(color: Color(0xffffffff)),
                  ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

void main() {
  const lone = <CaptionTurn>[(token: 1, top: 0, expiry: null)];
  const lower = <CaptionTurn>[(token: 2, top: 100, expiry: null)];
  const pair = <CaptionTurn>[
    (token: 1, top: 0, expiry: null),
    (token: 2, top: 100, expiry: null),
  ];
  const pushed = <CaptionTurn>[
    (token: 2, top: 0, expiry: null),
    (token: 3, top: 100, expiry: null),
  ];

  testWidgets(
    'join fades into the free slot; the first push carries the entry fade',
    (tester) async {
      final scene = _Scene(tester);
      await scene.mount([]);
      await scene.show(lone);
      expect(scene.top(0), 0);
      expect(scene.alpha(0), 1);
      await scene.show(pair);
      expect(scene.top(0), 0);
      expect(scene.alpha(0), 1);
      expect(scene.alpha(1), closeTo(.2, .001));
      await scene.advance(50);
      expect(scene.top(0), 0);
      expect(scene.top(1), 100);
      final entering = scene.alpha(1);
      expect(entering, inExclusiveRange(.2, 1));
      await scene.show(pair);
      expect(scene.alpha(1), entering);
      await scene.show(pushed);
      expect(scene.top(0), 100);
      expect(scene.alpha(0), entering);
      await scene.advance(30);
      expect(scene.top(0), inExclusiveRange(0, 100));
      expect(scene.top(1) - scene.top(0), closeTo(100, .01));
      await scene.advance(210);
      await tester.pumpAndSettle();
      expect(scene.top(0), 0);
      expect(scene.top(1), 100);
      expect(scene.alpha(1), 1);
      expect(tester.binding.transientCallbackCount, 0);
    },
  );

  testWidgets(
    'reversal brakes before descending; disjoint replacements do not inherit travel',
    (tester) async {
      final scene = _Scene(tester);
      await scene.mount(pair);
      await scene.show(pushed);
      await scene.advance(65);
      final survivor = scene.top(0);
      await scene.show(pair);
      expect(scene.top(1), closeTo(survivor, .01));
      await scene.advance(12);
      expect(scene.top(1), inInclusiveRange(survivor - 10.01, survivor));
      await scene.advance(85);
      expect(scene.top(1), greaterThan(survivor));
      await scene.show(const [
        (token: 4, top: 0, expiry: null),
        (token: 5, top: 100, expiry: null),
      ]);
      expect(scene.top(0), 0);
      expect(scene.top(1), 100);
      expect(scene.alpha(0), closeTo(.2, .001));
      expect(scene.alpha(1), scene.alpha(0));
      await scene.advance(110);
      expect(scene.alpha(0), 1);
      expect(tester.binding.transientCallbackCount, 0);
    },
  );

  for (final index in [0, 1]) {
    testWidgets('expiry preserves resting slot $index', (tester) async {
      final scene = _Scene(tester);
      await scene.mount(pair);
      final survivor = [pair[index]];
      await scene.show(survivor);
      await scene.advance(90);
      await scene.show(survivor);
      await scene.advance(250);
      expect(scene.top(0), index * 100);
      expect(scene.alpha(0), 1);
      expect(tester.binding.transientCallbackCount, 0);
      if (index == 1) {
        await scene.show(pushed);
        expect(scene.top(0), 100);
        await scene.advance(65);
        expect(scene.top(0), closeTo(50, .01));
        await tester.pumpAndSettle();
        expect(scene.top(0), 0);
        expect(scene.top(1), 100);
      }
    });

    testWidgets('expiry keeps the push to slot $index on time', (tester) async {
      final scene = _Scene(tester);
      await scene.mount(pair);
      await scene.show(pushed);
      await scene.advance(65);
      final top = scene.top(index);
      final alpha = scene.alpha(index);
      final survivor = [pushed[index]];
      await scene.show(survivor);
      expect(scene.top(0), closeTo(top, .01));
      expect(scene.alpha(0), alpha);
      await scene.advance(30);
      expect(scene.top(0), inExclusiveRange(index * 100, top));
      await scene.show(survivor);
      await scene.advance(35);
      expect(scene.top(0), index * 100);
      await scene.advance(110);
      expect(scene.alpha(0), 1);
      expect(tester.binding.transientCallbackCount, 0);
    });
  }

  testWidgets('recovery and clear cancel active pushes', (tester) async {
    final scene = _Scene(tester);
    await scene.mount(lower);
    expect(scene.top(0), 100);
    expect(scene.alpha(0), 1);
    await scene.show(pushed);
    await scene.advance(40);
    await scene.show(lower, epoch: 1);
    expect(scene.top(0), 100);
    expect(scene.alpha(0), 1);
    expect(tester.binding.transientCallbackCount, 0);
    await scene.show(pushed, epoch: 1);
    await scene.advance(40);
    await scene.show([], epoch: 2);
    expect(
      find.descendant(of: scene.viewport, matching: find.byType(CaptionFade)),
      findsNothing,
    );
    await scene.show(lone, epoch: 2);
    await scene.advance(300);
    expect(scene.top(0), 0);
    expect(scene.alpha(0), 1);
    expect(tester.binding.transientCallbackCount, 0);
  });

  testWidgets(
    'only the expiring turn fades and a new turn cancels the old wake',
    (tester) async {
      final scene = _Scene(tester);
      await scene.mount(pair);
      final expiry = DateTime.now().millisecondsSinceEpoch + 600;
      await scene.show([
        (token: 1, top: 0, expiry: expiry),
        (token: 2, top: 100, expiry: null),
      ]);
      await scene.advance(390);
      expect(scene.alpha(0), 1);
      expect(tester.binding.transientCallbackCount, 0);
      await scene.advance(140);
      expect(scene.alpha(0), inExclusiveRange(0, 1));
      expect(scene.alpha(1), 1);
      await scene.advance(80);
      expect(scene.alpha(0), 0);
      expect(tester.binding.transientCallbackCount, 0);
      await scene.show([
        (token: 1, top: 0, expiry: expiry + 500),
        (token: 2, top: 100, expiry: null),
      ]);
      await scene.show(pushed);
      await scene.advance(250);
      await tester.pumpAndSettle();
      await scene.advance(1200);
      expect(scene.alpha(0), 1);
      expect(scene.alpha(1), 1);
      expect(tester.binding.transientCallbackCount, 0);
    },
  );
}
