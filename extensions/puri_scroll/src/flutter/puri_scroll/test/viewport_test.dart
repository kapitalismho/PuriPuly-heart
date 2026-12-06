import 'package:flet/flet.dart';
import 'package:flutter/gestures.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' as material;
import 'package:provider/provider.dart';
import 'package:puri_scroll/puri_scroll.dart';

class _Backend extends FletBackend {
  _Backend(Extension extension)
      : super(
          pageUri: Uri.parse('http://127.0.0.1/'),
          assetsDir: '',
          multiView: false,
          extensions: [extension],
        );

  final scrollEvents = <Map<String, dynamic>>[];

  @override
  void triggerControlEvent(Control control, String eventName, [dynamic data]) {
    if (control.id == 3 && eventName == 'scroll') {
      scrollEvents.add(Map<String, dynamic>.from(data as Map));
    }
  }
}

const _viewportKey = ValueKey<String>('viewport');

class _Fixture {
  final extension = Extension();
  late final backend = _Backend(extension);
  late final Control control;

  Future<void> mount(
    WidgetTester tester, {
    bool nested = false,
    bool follow = false,
    bool lazy = false,
    int interval = 0,
  }) async {
    final children = [
      if (nested)
        {
          '_i': 100,
          '_c': 'TextField',
          'multiline': true,
          'min_lines': 4,
          'max_lines': 4,
          'value': List.generate(50, (i) => 'Editable line $i').join('\n'),
        },
      for (var i = 0; i < (lazy ? 250 : 25); i++)
        {
          '_i': i + 10,
          '_c': 'Container',
          'height': 60,
          'key': {'_type': 'scroll', 'value': 'row-$i'},
          'content': {'_i': i + 1000, '_c': 'Text', 'value': 'Row $i'},
        },
    ];
    control = Control.fromMap({
      '_i': 3,
      '_c': lazy ? 'PuriListView' : 'PuriScrollView',
      'scroll': {'mode': 'always', 'thickness': 12},
      'on_scroll': true,
      'scroll_interval': interval,
      'follow_to_end': follow,
      'auto_scroll_animation': 240,
      if (lazy) ...{
        'spacing': 16,
        'padding': {'right': 8, 'bottom': 12},
        'controls': children,
      } else
        'content': {
          '_i': 4,
          '_c': 'Column',
          'spacing': 0,
          'horizontal_alignment': 'stretch',
          'controls': children,
        },
    }, backend);
    await tester.pumpWidget(
      ChangeNotifierProvider<FletBackend>.value(
        value: backend,
        child: material.MaterialApp(
          theme: material.ThemeData(platform: TargetPlatform.windows),
          home: material.Scaffold(
            body: Center(
              child: SizedBox(
                key: _viewportKey,
                width: 400,
                height: 300,
                child: ControlWidget(control: control),
              ),
            ),
          ),
        ),
      ),
    );
    await tester.pumpAndSettle();
  }

  void resizeTail(double height) {
    final tail = control.child('content')!.children('controls').last;
    tail.properties['height'] = height;
    tail.notifyListeners();
  }

  ScrollPosition position(WidgetTester tester) =>
      tester.state<ScrollableState>(find.byType(Scrollable).first).position;

  Future<void> advanceFollowToFirstMovement(WidgetTester tester) async {
    final current = position(tester);
    final start = current.pixels;
    for (var frame = 0; frame < 8 && current.pixels == start; frame++) {
      await tester.pump(const Duration(milliseconds: 10));
    }
  }

  Future<dynamic> scrollTo(Map<String, dynamic> args) =>
      control.invokeMethod('scroll_to', args, const Duration(seconds: 1));

  Future<void> wheel(
    WidgetTester tester,
    double dy, {
    Offset? at,
    PointerDeviceKind kind = PointerDeviceKind.mouse,
  }) async {
    tester.binding.handlePointerEvent(PointerScrollEvent(
      kind: kind,
      position: at ?? tester.getCenter(find.byKey(_viewportKey)),
      scrollDelta: Offset(0, dy),
    ));
    await tester.pump();
  }

  Future<void> unmount(WidgetTester tester) async {
    await tester.pumpWidget(const SizedBox.shrink());
    await tester.pumpAndSettle();
    backend.dispose();
  }
}

void main() {
  testWidgets('single notch is gradual, exact, and reported as user input', (tester) async {
    final fixture = _Fixture();
    await fixture.mount(tester);
    final position = fixture.position(tester);
    await fixture.wheel(tester, 100);
    expect(position.pixels, 0);
    await tester.pump(const Duration(milliseconds: 30));
    expect(position.pixels, allOf(greaterThan(0), lessThan(100)));
    await tester.pumpAndSettle();
    expect(position.pixels, closeTo(100, 0.01));
    expect(fixture.backend.scrollEvents, contains(allOf(
      containsPair('event_type', 'user'),
      containsPair('direction', 'reverse'),
      containsPair('max_scroll_extent', 1200.0),
      containsPair('viewport_dimension', 300.0),
    )));
    expect(fixture.backend.scrollEvents, contains(containsPair('event_type', 'update')));
    expect(fixture.backend.scrollEvents, contains(containsPair('event_type', 'end')));
    expect(tester.binding.transientCallbackCount, 0);
    await fixture.unmount(tester);
  });

  for (final lazy in [false, true]) {
    final viewport = lazy ? 'lazy list' : 'content viewport';
    testWidgets('$viewport keeps moving through another notch and reverses', (tester) async {
      const frame = Duration(milliseconds: 16);
      const notch = 100.0;
      const endpoint = 2 * notch;
      final fixture = _Fixture();
      await fixture.mount(tester, lazy: lazy);
      final position = fixture.position(tester);

      Future<void> pumpFrames(int count) async {
        for (var i = 0; i < count; i++) {
          await tester.pump(frame);
        }
      }

      await fixture.wheel(tester, notch);
      await pumpFrames(3);
      final beforeNotch = position.pixels;
      await tester.pump(frame);
      final atNotch = position.pixels;
      expect(atNotch, allOf(greaterThan(beforeNotch), lessThan(notch)));
      final incomingStep = atNotch - beforeNotch;

      await fixture.wheel(tester, notch);
      await tester.pump(frame);
      final outgoingStep = position.pixels - atNotch;
      expect(
        outgoingStep,
        allOf(greaterThan(incomingStep / 2), lessThan(incomingStep * 2)),
        reason: 'Another notch should neither stall nor surge on the next frame.',
      );
      await tester.pumpAndSettle();
      expect(position.pixels, closeTo(endpoint, 0.01));

      await fixture.wheel(tester, notch);
      await pumpFrames(6);
      final atReverse = position.pixels;
      expect(atReverse, allOf(greaterThan(endpoint), lessThan(endpoint + notch)));
      await fixture.wheel(tester, -notch);
      await pumpFrames(3);
      expect(position.pixels, allOf(greaterThanOrEqualTo(endpoint), lessThan(atReverse)));
      await tester.pumpAndSettle();
      expect(position.pixels, closeTo(endpoint, 0.01));
      expect(tester.binding.transientCallbackCount, 0);
      await fixture.unmount(tester);
    });
  }

  testWidgets('rapid notches accumulate, reversal subtracts, extent does not rebound', (tester) async {
    final fixture = _Fixture();
    await fixture.mount(tester);
    final position = fixture.position(tester);
    await fixture.wheel(tester, 100);
    await tester.pump(const Duration(milliseconds: 20));
    await fixture.wheel(tester, 100);
    await fixture.wheel(tester, 100);
    await fixture.wheel(tester, -100);
    await tester.pumpAndSettle();
    expect(position.pixels, closeTo(200, 0.01));
    await fixture.scrollTo({'offset': 1190, 'duration': 0});
    await fixture.wheel(tester, 100);
    await fixture.wheel(tester, 100);
    await tester.pumpAndSettle();
    expect(position.pixels, position.maxScrollExtent);
    await fixture.wheel(tester, -100);
    await tester.pumpAndSettle();
    expect(position.pixels, closeTo(1100, 0.01));
    await fixture.unmount(tester);
  });

  testWidgets('wheel interrupts program motion; offset and keyed scroll reclaim it', (tester) async {
    final fixture = _Fixture();
    await fixture.mount(tester);
    final position = fixture.position(tester);
    await fixture.scrollTo({'offset': -1, 'duration': 240, 'curve': 'easeOutCubic'});
    expect(position.pixels, 0);
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 40));
    final interruptedAt = position.pixels;
    expect(interruptedAt, allOf(greaterThan(100), lessThan(1200)));
    await fixture.wheel(tester, -100);
    await tester.pumpAndSettle();
    expect(position.pixels, closeTo(interruptedAt - 100, 0.01));
    await fixture.wheel(tester, 100);
    await tester.pump(const Duration(milliseconds: 20));
    await fixture.scrollTo({'offset': 40, 'duration': 0});
    await tester.pumpAndSettle();
    expect(position.pixels, closeTo(40, 0.01));
    await fixture.wheel(tester, 100);
    await fixture.scrollTo({
      'scroll_key': {'_type': 'scroll', 'value': 'row-17'},
      'duration': 220,
    });
    await tester.pumpAndSettle();
    expect(position.pixels, closeTo(17 * 60, 0.01));
    await fixture.wheel(tester, -100);
    await tester.pump(const Duration(milliseconds: 20));
    await fixture.unmount(tester);
    expect(tester.binding.transientCallbackCount, 0);
    expect(fixture.control.hasInvokeMethodListeners, isFalse);
  });

  testWidgets('dragging the real scrollbar cancels a pending wheel target', (tester) async {
    final fixture = _Fixture();
    await fixture.mount(tester);
    final position = fixture.position(tester);
    final topRight = tester.getTopRight(find.byKey(_viewportKey));
    await fixture.wheel(tester, 100);
    await tester.pump(const Duration(milliseconds: 20));
    expect(position.pixels, allOf(greaterThan(0), lessThan(100)));
    final thumb = await tester.startGesture(
      topRight + const Offset(-6, 32),
      kind: PointerDeviceKind.mouse,
    );
    await thumb.moveBy(const Offset(0, 20));
    await tester.pump();
    await thumb.moveBy(const Offset(0, 80));
    await tester.pump();
    expect(position.pixels, greaterThan(300));
    final draggedTo = position.pixels;
    await thumb.up();
    await tester.pumpAndSettle();
    expect(position.pixels, closeTo(draggedTo, 0.01));
    await fixture.wheel(tester, -100);
    await tester.pumpAndSettle();
    expect(position.pixels, closeTo(draggedTo - 100, 0.01));
    await fixture.unmount(tester);
  });

  testWidgets('the inner editable viewport owns wheel until its extent', (tester) async {
    final fixture = _Fixture();
    await fixture.mount(tester, nested: true);
    final outer = fixture.position(tester);
    final inner = tester.state<ScrollableState>(find.byType(Scrollable).last).position;
    final at = tester.getCenter(find.byType(EditableText));
    await fixture.wheel(tester, 100, at: at);
    await tester.pumpAndSettle();
    expect(inner.pixels, greaterThan(0));
    expect(outer.pixels, 0);
    expect(fixture.backend.scrollEvents, isEmpty);
    inner.jumpTo(inner.maxScrollExtent);
    await fixture.wheel(tester, 100, at: at);
    await tester.pumpAndSettle();
    expect(inner.pixels, inner.maxScrollExtent);
    expect(outer.pixels, closeTo(100, 0.01));
    await fixture.unmount(tester);
  });

  testWidgets('a non-mouse scroll signal replaces the wheel animation', (tester) async {
    final fixture = _Fixture();
    await fixture.mount(tester);
    await fixture.wheel(tester, 100);
    await tester.pump(const Duration(milliseconds: 20));
    final before = fixture.position(tester).pixels;
    await fixture.wheel(tester, 40, kind: PointerDeviceKind.trackpad);
    expect(fixture.position(tester).pixels, closeTo(before + 40, 0.01));
    await tester.pumpAndSettle();
    expect(fixture.position(tester).pixels, closeTo(before + 40, 0.01));
    await fixture.unmount(tester);
  });

  testWidgets('wheel escapes same-frame growth and returning resumes in-place follow', (tester) async {
    final fixture = _Fixture();
    await fixture.mount(tester, follow: true);
    final position = fixture.position(tester);
    expect(position.pixels, 1200);
    fixture.resizeTail(160);
    fixture.control.notifyListeners();
    await tester.pump();
    expect(position.maxScrollExtent, 1300);
    expect(position.pixels, 1200);
    await fixture.wheel(tester, -100);
    await tester.pumpAndSettle();
    expect(position.maxScrollExtent, 1300);
    expect(position.pixels, closeTo(1100, 0.01));
    expect(fixture.backend.scrollEvents, contains(containsPair('direction', 'forward')));

    fixture.resizeTail(260);
    await tester.pumpAndSettle();
    expect(position.maxScrollExtent, 1400);
    expect(position.pixels, closeTo(1100, 0.01));
    await fixture.wheel(tester, 350);
    await tester.pumpAndSettle();
    expect(position.pixels, 1400);

    fixture.resizeTail(360);
    await fixture.advanceFollowToFirstMovement(tester);
    expect(position.pixels, allOf(greaterThan(1400), lessThan(1500)));
    await tester.pumpAndSettle();
    expect(position.pixels, 1500);
    fixture.resizeTail(210);
    await tester.pumpAndSettle();
    expect(position.pixels, 1350);
    fixture.resizeTail(410);
    await fixture.advanceFollowToFirstMovement(tester);
    expect(position.isScrollingNotifier.value, isTrue);
    await fixture.unmount(tester);
    expect(tester.binding.transientCallbackCount, 0);
    expect(fixture.control.hasInvokeMethodListeners, isFalse);
  });

  testWidgets('thumb drag interrupts active follow and later growth does not reclaim it', (tester) async {
    final fixture = _Fixture();
    await fixture.mount(tester, follow: true);
    final position = fixture.position(tester);
    fixture.resizeTail(360);
    await fixture.advanceFollowToFirstMovement(tester);
    final beforeDrag = position.pixels;
    expect(beforeDrag, allOf(greaterThan(1200), lessThan(1500)));
    final view = tester.getRect(find.byKey(_viewportKey));
    final thumbExtent = view.height * view.height / (position.maxScrollExtent + view.height);
    final thumbCenter = thumbExtent / 2 +
        (view.height - thumbExtent) * position.pixels / position.maxScrollExtent;
    final drag = await tester.startGesture(
      Offset(view.right - 6, view.top + thumbCenter),
      kind: PointerDeviceKind.mouse,
    );
    await drag.moveBy(const Offset(0, -20));
    await tester.pump();
    await drag.moveBy(const Offset(0, -40));
    await tester.pump();
    final reading = position.pixels;
    expect(reading, lessThan(beforeDrag - 100));
    fixture.resizeTail(460);
    await tester.pump(const Duration(milliseconds: 300));
    expect(position.pixels, closeTo(reading, 0.01));
    await drag.up();
    await tester.pumpAndSettle();
    expect(position.pixels, closeTo(reading, 0.01));
    await fixture.unmount(tester);
  });

  testWidgets('History-style reverse transition and instant restore supersede wheel', (tester) async {
    final fixture = _Fixture();
    await fixture.mount(tester, interval: -1);
    await fixture.scrollTo({'offset': 210, 'duration': 0});
    await fixture.wheel(tester, 100);
    await tester.pump(const Duration(milliseconds: 20));
    expect(fixture.position(tester).pixels, greaterThan(210));

    fixture.control.properties['reverse'] = true;
    fixture.control.notifyListeners();
    await tester.pump();
    await fixture.scrollTo({'offset': 180, 'duration': 0});
    await tester.pumpAndSettle();
    expect(fixture.position(tester).axisDirection, AxisDirection.up);
    expect(fixture.position(tester).pixels, closeTo(180, 0.01));

    fixture.backend.scrollEvents.clear();
    await fixture.wheel(tester, -100);
    await tester.pumpAndSettle();
    expect(fixture.position(tester).pixels, closeTo(280, 0.01));
    expect(fixture.backend.scrollEvents, contains(containsPair('direction', 'reverse')));
    final terminal = fixture.backend.scrollEvents.lastWhere((e) => e['event_type'] == 'end');
    expect(terminal['pixels'], closeTo(280, 0.01));
    await fixture.unmount(tester);
  });

  testWidgets('populated modal builds on demand and scrolls smoothly to mounted keys', (tester) async {
    final fixture = _Fixture();
    await fixture.mount(tester, lazy: true);
    final position = fixture.position(tester);
    expect(fixture.backend.globalKeys['row-0']?.currentContext, isNotNull);
    expect(fixture.backend.globalKeys['row-102']?.currentContext, isNull);
    expect(fixture.backend.globalKeys.length, lessThan(20));
    await fixture.scrollTo({'offset': 100 * 76, 'duration': 0});
    await tester.pumpAndSettle();
    expect(find.text('Row 102'), findsOneWidget);
    expect(fixture.backend.globalKeys['row-249']?.currentContext, isNull);
    await fixture.scrollTo({
      'scroll_key': {'_type': 'scroll', 'value': 'row-102'},
      'duration': 220,
    });
    await tester.pumpAndSettle();
    expect(position.pixels, closeTo(102 * 76, 0.01));
    await fixture.wheel(tester, 100);
    await tester.pump(const Duration(milliseconds: 30));
    expect(position.pixels, allOf(greaterThan(102 * 76), lessThan(102 * 76 + 100)));
    await tester.pumpAndSettle();
    expect(position.pixels, closeTo(102 * 76 + 100, 0.01));
    await fixture.unmount(tester);
  });
}
