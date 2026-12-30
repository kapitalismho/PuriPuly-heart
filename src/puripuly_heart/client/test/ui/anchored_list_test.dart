import 'package:flutter/gestures.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:puripuly_client/ui/anchored_list.dart';
import 'package:puripuly_client/ui/glide.dart';

class _Row extends StatefulWidget {
  const _Row(this.id, this.height, this.made);
  final String id;
  final double height;
  final List<String> made;

  @override
  State<_Row> createState() => _RowState();
}

class _RowState extends State<_Row> {
  @override
  void initState() {
    super.initState();
    widget.made.add(widget.id);
  }

  @override
  Widget build(BuildContext context) =>
      SizedBox(height: widget.height, child: Text(widget.id));
}

class _Scene {
  _Scene(this.tester);
  final WidgetTester tester;
  final controller = GlideController();
  final made = <String>[];
  final heights = <String, double>{};
  List<String> ids = [for (var i = 0; i < 60; i++) 'r$i'];

  Future<void> show() => tester.pumpWidget(
    Directionality(
      textDirection: TextDirection.ltr,
      child: Center(
        child: SizedBox(
          width: 300,
          height: 400,
          child: AnchoredList(
            controller: controller,
            ids: ids,
            builder: (context, id) => _Row(id, heights[id] ?? 60, made),
          ),
        ),
      ),
    ),
  );

  Future<void> add(String id) {
    ids = [...ids, id];
    return show();
  }

  double top(String id) => tester.getTopLeft(find.text(id)).dy;

  void wheel(double by) => tester.binding.handlePointerEvent(
    PointerScrollEvent(
      position: tester.getCenter(find.byType(AnchoredList)),
      scrollDelta: Offset(0, by) / tester.view.devicePixelRatio,
    ),
  );

  Future<void> glide() async {
    await tester.pump();
    for (var i = 0; i < 12; i++) {
      await tester.pump(const Duration(milliseconds: 16));
    }
  }

  Future<void> rest() => tester.pump(const Duration(milliseconds: 400));
}

void main() {
  testWidgets('wheeling up makes each older row once', (tester) async {
    final scene = _Scene(tester);
    await scene.show();
    for (var i = 0; i < 12; i++) {
      scene.wheel(-100);
      await scene.glide();
    }
    expect(find.text('r38'), findsOneWidget);
    expect(scene.made.toSet().length, scene.made.length);
    await scene.rest();
  });

  for (final (name, settled) in [
    ('right after a scroll', false),
    ('after a rest', true),
  ]) {
    testWidgets('a reader stays put when the talk goes on $name', (
      tester,
    ) async {
      final scene = _Scene(tester);
      await scene.show();
      scene.wheel(-300);
      await scene.glide();
      if (settled) {
        await scene.rest();
      }
      final top = scene.top('r52');
      await scene.add('new');
      expect(scene.top('r52'), top);
      scene.heights['r59'] = 140;
      await scene.show();
      expect(scene.top('r52'), top);
      await scene.rest();
      expect(scene.top('r52'), top);
    });
  }

  testWidgets('a message during a glide does not change its distance', (
    tester,
  ) async {
    final scene = _Scene(tester);
    await scene.show();
    final before = scene.top('r54');
    scene.wheel(-300);
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 50));
    final midway = scene.top('r54');
    expect(midway, inExclusiveRange(before, before + 300));
    await scene.add('new');
    expect(scene.top('r54'), closeTo(midway, .01));
    await scene.glide();
    expect(scene.top('r54'), closeTo(before + 300, .01));
    await scene.rest();
  });

  testWidgets('pressed rows survive the rest and new messages', (tester) async {
    final scene = _Scene(tester);
    await scene.show();
    scene.wheel(-300);
    await scene.glide();
    final press = await tester.startGesture(
      tester.getCenter(find.text('r52')),
      kind: PointerDeviceKind.mouse,
    );
    await tester.pump();
    final row = tester.state(
      find.ancestor(of: find.text('r52'), matching: find.byType(_Row)),
    );
    await scene.rest();
    await scene.add('new');
    expect(row.mounted, isTrue);
    await press.up();
  });

  testWidgets('nothing scrolls past the oldest row', (tester) async {
    final scene = _Scene(tester);
    scene.ids = [for (var i = 0; i < 20; i++) 'r$i'];
    scene.heights['r12'] = 95;
    await scene.show();
    final top = tester.getTopLeft(find.byType(AnchoredList)).dy;
    for (var i = 0; i < 20; i++) {
      scene.wheel(-100);
      await scene.glide();
      await scene.rest();
    }
    expect(scene.top('r0'), closeTo(top, .01));
    await scene.add('new');
    expect(scene.top('r0'), closeTo(top, .01));
    scene.wheel(-100);
    await scene.glide();
    expect(scene.top('r0'), closeTo(top, .01));
    await scene.rest();
  });

  testWidgets('back at the end, the list follows new messages', (tester) async {
    final scene = _Scene(tester);
    await scene.show();
    final last = scene.top('r59');
    scene.wheel(-300);
    await scene.glide();
    await scene.rest();
    scene.wheel(300);
    await scene.glide();
    expect(scene.top('r59'), closeTo(last, .01));
    await scene.add('new');
    expect(scene.top('new'), closeTo(last, .01));
    await scene.rest();
  });
}
