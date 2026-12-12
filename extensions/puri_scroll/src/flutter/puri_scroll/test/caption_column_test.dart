import 'package:flet/flet.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' as material;
import 'package:provider/provider.dart';
import 'package:puri_scroll/caption_column.dart';
import 'package:puri_scroll/puri_scroll.dart';

class _Scene {
  _Scene(this.tester);
  final WidgetTester tester;
  final backend = FletBackend(
    pageUri: Uri.parse('http://127.0.0.1/'),
    assetsDir: '',
    multiView: false,
    extensions: [Extension()],
  );
  late final Control column;
  final viewport = find.byType(CaptionColumnControl);
  Finder card(int i) =>
      find.descendant(of: viewport, matching: find.byType(Opacity)).at(i);
  double top(int i) =>
      tester.getTopLeft(card(i)).dy - tester.getTopLeft(viewport).dy;
  double alpha(int i) => tester.widget<Opacity>(card(i)).opacity;
  Future<void> advance(int ms) => tester.pump(Duration(milliseconds: ms));

  Future<void> mount(List<List<num?>> turns) async {
    column = Control.fromMap({
      '_i': 3,
      '_c': 'PuriCaptionColumn',
      'width': 400,
      'height': 190,
      'turns': turns,
      'controls': [
        for (var i = 0; i < 2; i++)
          {'_i': 10 + i, '_c': 'Container', 'height': 90, 'bgcolor': 'white'},
      ],
    }, backend);
    await tester.pumpWidget(
      ChangeNotifierProvider<FletBackend>.value(
        value: backend,
        child: material.MaterialApp(
          home: Center(child: ControlWidget(control: column)),
        ),
      ),
    );
    await tester.pumpAndSettle();
  }

  Future<void> show(List<List<num?>> turns, {int epoch = 0}) async {
    column.properties['turns'] = turns;
    column.properties['reset_epoch'] = epoch;
    column.notifyListeners();
    await tester.pump();
  }
}

void main() {
  const lone = [
    [1, 0, null],
  ];
  const lower = [
    [2, 100, null],
  ];
  const pair = [
    [1, 0, null],
    [2, 100, null],
  ];
  const pushed = [
    [2, 0, null],
    [3, 100, null],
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
      await scene.show([
        [4, 0, null],
        [5, 100, null],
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
      find.descendant(of: scene.viewport, matching: find.byType(Opacity)),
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
        [1, 0, expiry],
        [2, 100, null],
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
        [1, 0, expiry + 500],
        [2, 100, null],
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
