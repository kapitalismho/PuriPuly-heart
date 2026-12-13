import 'dart:io';
import 'dart:ui' as ui;

import 'package:flet/flet.dart' show Control, ControlWidget, FletBackend;
import 'package:flutter/foundation.dart' show listEquals;
import 'package:flutter/gestures.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart' as material;
import 'package:provider/provider.dart';
import 'package:puri_scroll/puri_scroll.dart';
import 'package:puri_scroll/reading_text.dart';

const font = 'ReadingTestNoto';

ReadingParagraph caption(
  List<ReadingRun> runs, {
  int lines = 2,
  double base = 25,
  double reading = 18,
  String family = font,
}) => ReadingParagraph(
  text: runs.map((run) => run.$1).join(),
  runs: runs,
  style: TextStyle(
    fontSize: base,
    height: 1.24,
    fontFamily: family,
    fontFamilyFallback: const [font],
    color: const Color(0xffffffff),
  ),
  readingSize: reading,
  readingBand: (reading * 1.24).ceilToDouble() + 2,
  align: TextAlign.center,
  maxLines: lines,
);

ReadingLayout layout(ReadingParagraph text, double width) => ReadingLayout(
  text,
  BoxConstraints(maxWidth: width),
  TextDirection.ltr,
  TextScaler.noScaling,
  null,
);

typedef _InkBand = ({int role, int top, List<int> rgba});

Future<List<_InkBand>> _scanSlot(WidgetTester tester, Key key) async {
  final surface = tester.renderObject<RenderRepaintBoundary>(find.byKey(key));
  final width = surface.size.width.round();
  final data = (await tester.runAsync(() async {
    final image = await surface.toImage();
    try {
      return (await image.toByteData(format: ui.ImageByteFormat.rawRgba))!;
    } finally {
      image.dispose();
    }
  }))!;
  return _decodeBands(data, width);
}

List<_InkBand> _decodeBands(ByteData data, int width) {
  final bytes = data.buffer.asUint8List(data.offsetInBytes, data.lengthInBytes);
  final bands = <_InkBand>[];
  int? previous;
  for (var row = 0; row < bytes.length; row += width * 4) {
    int? current;
    for (var x = 0; x < width; x++) {
      final p = row + x * 4;
      if (bytes[p + 3] == 0) continue;
      final color = bytes[p] > bytes[p + 2] ? 0 : 1;
      if (current != null && current != color) fail('Role ink overlaps');
      current = color;
    }
    if (current != null) {
      if (previous != current) {
        bands.add((role: current, top: row ~/ (width * 4), rgba: <int>[]));
      }
      bands.last.rgba.addAll(bytes.getRange(row, row + width * 4));
    }
    previous = current;
  }
  return bands;
}

Future<({int up, List<int> rgba})> _rowStock(
  WidgetTester tester,
  ReadingParagraph role,
  String text,
  ReadingRun? pair,
  int width, {
  required bool split,
  bool guide = false,
}) async {
  const rail = 80;
  final layout = ReadingLayout(
    ReadingParagraph(
      text: text,
      runs: pair == null ? const [] : [pair],
      style: role.style,
      readingSize: role.readingSize,
      readingBand: pair == null ? 0 : role.readingBand,
      align: role.align,
      maxLines: 1,
    ),
    BoxConstraints(maxWidth: width.toDouble()),
    TextDirection.ltr,
    TextScaler.noScaling,
    null,
    singlePhysicalRow: split,
  );
  try {
    final recorder = ui.PictureRecorder();
    final canvas = Canvas(recorder);
    final paragraph = layout.paragraph;
    double baseline(TextPainter p) =>
        p.computeDistanceToActualBaseline(TextBaseline.alphabetic);
    if (!guide) paragraph.paint(canvas, Offset(0, rail - baseline(paragraph)));
    if (pair != null) {
      final box = paragraph.inlinePlaceholderBoxes!.single.toRect();
      final unit = guide
          ? layout.pairs.single.reading
          : layout.pairs.single.base;
      unit.paint(
        canvas,
        Offset(
          box.center.dx - unit.width / 2,
          guide ? rail.toDouble() : rail - baseline(unit),
        ),
      );
    }
    final picture = recorder.endRecording();
    try {
      final bytes = (await tester.runAsync(() async {
        final image = await picture.toImage(width, 2 * rail);
        try {
          return (await image.toByteData(format: ui.ImageByteFormat.rawRgba))!;
        } finally {
          image.dispose();
        }
      }))!;
      final band = _decodeBands(bytes, width).single;
      expect(band.top, greaterThan(0));
      expect(band.top + band.rgba.length ~/ (4 * width), lessThan(2 * rail));
      return (up: rail - band.top, rgba: band.rgba);
    } finally {
      picture.dispose();
    }
  } finally {
    layout.dispose();
  }
}

Future<List<_InkBand>> _observeSlot(
  WidgetTester tester,
  Key key,
  List<int> roles,
) async {
  for (var attempt = 0; attempt < 12; attempt++) {
    final observed = await _scanSlot(tester, key);
    if (listEquals(observed.map((b) => b.role).toList(), roles))
      return observed;
    await tester.pump();
  }
  fail('No frame with complete ink bands $roles');
}

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();
  setUpAll(() async {
    final file = File(
      '../../../../../src/puripuly_heart/data/fonts/NotoSansCJK-Medium.ttc',
    );
    await (FontLoader(
      font,
    )..addFont(file.readAsBytes().then(ByteData.sublistView))).load();
  });
  test('whole pairs wrap, ellipsized pairs have no visible reading', () {
    final runs = <ReadingRun>[('東京', 'とうきょう'), ('西安', "xī'ān")];
    final full = layout(caption(runs), 400);
    final width =
        full.paragraph.inlinePlaceholderBoxes!.first.toRect().width + 2;
    final wrapped = layout(caption(runs), width);
    final clipped = layout(caption(runs, lines: 1), width);
    addTearDown(() {
      full.dispose();
      wrapped.dispose();
      clipped.dispose();
    });
    final boxes = wrapped.paragraph.inlinePlaceholderBoxes!;
    expect(boxes.length, 2);
    expect(boxes.last.top, greaterThan(boxes.first.top));
    expect(clipped.truncated, isTrue);
    expect(clipped.paragraph.didExceedMaxLines, isFalse);
    expect(
      clipped.paragraph.inlinePlaceholderBoxes!
          .where((box) => !box.toRect().isEmpty)
          .length,
      lessThan(2),
    );
  });
  test('pair too wide even on a fresh line keeps complete source and drops only its reading', () {
    final shaped = layout(
      caption([
        ('👩‍🚀á', null),
        ('韓', 'a very long impossible reading'),
        ('国', 'くに'),
      ]),
      70,
    );
    addTearDown(shaped.dispose);
    expect(
      shaped.paragraph.plainText.replaceAll('\u200e', ''),
      '👩‍🚀á韓\uFFFC',
    );
    expect(
      shaped.paragraph.inlinePlaceholderBoxes!.where(
        (box) => !box.toRect().isEmpty,
      ),
      hasLength(1),
    );
  });
  for (final size in [18.0, 22.0]) {
    test('all ink fits $size reading band with Noto and fallback', () async {
      for (final family in [font, 'MissingPrimaryFont']) {
        for (final label in ["xī'ān lǜ jiǎng", 'がぎぱっきょう', '학교 학교에서']) {
          final paragraph = caption(
            [('東京', label)],
            lines: 1,
            base: size == 18 ? 25 : 41,
            reading: size,
            family: family,
          );
          final result = layout(paragraph, 400);
          final baseHeight = result.paragraph.height;
          expect(
            baseHeight,
            lessThanOrEqualTo((paragraph.style.fontSize! * 1.24).ceil()),
          );
          const extra = 8.0;
          final labelPainter = TextPainter(
            text: TextSpan(
              text: label,
              style: paragraph.style.copyWith(fontSize: size, height: 1.15),
            ),
            textDirection: TextDirection.ltr,
          )..layout();
          final rect = result.paragraph.inlinePlaceholderBoxes!.single.toRect();
          final recorder = ui.PictureRecorder();
          labelPainter.paint(
            Canvas(recorder),
            Offset(
              rect.center.dx - labelPainter.width / 2,
              extra + baseHeight + (result.band - labelPainter.height) / 2,
            ),
          );
          final picture = recorder.endRecording();
          final image = await picture.toImage(
            400,
            (result.size.height + 2 * extra).ceil(),
          );
          final pixels = (await image.toByteData(
            format: ui.ImageByteFormat.rawRgba,
          ))!;
          final ink = [
            for (var i = 3; i < pixels.lengthInBytes; i += 4)
              if (pixels.getUint8(i) > 0) (i ~/ 4) ~/ 400,
          ];
          expect(ink, isNotEmpty);
          expect(
            ink.first,
            greaterThanOrEqualTo((extra + baseHeight).floor()),
            reason: label,
          );
          expect(
            ink.last,
            lessThan((extra + result.size.height).ceil()),
            reason: label,
          );
          image.dispose();
          picture.dispose();
          labelPainter.dispose();
          result.dispose();
        }
      }
    });
  }
  testWidgets(
    'late annotation repaints an existing paragraph then clear removes reading ink',
    (tester) async {
      const key = ValueKey('reading-surface');
      Future<void> show(String? reading) async => tester.pumpWidget(
        Directionality(
          textDirection: TextDirection.ltr,
          child: MediaQuery(
            data: const MediaQueryData(),
            child: Center(
              child: SizedBox(
                width: 180,
                child: RepaintBoundary(
                  key: key,
                  child: caption([('東京', reading)]),
                ),
              ),
            ),
          ),
        ),
      );
      Future<int> readingPixels() async {
        final boundary = tester.renderObject<RenderRepaintBoundary>(
          find.byKey(key),
        );
        final image = await boundary.toImage();
        final bytes = (await image.toByteData(
          format: ui.ImageByteFormat.rawRgba,
        ))!;
        final start = (image.height - 20) * image.width * 4 + 3;
        var n = 0;
        for (var i = start; i < bytes.lengthInBytes; i += 4) {
          if (bytes.getUint8(i) > 0) n++;
        }
        image.dispose();
        return n;
      }

      await show(null);
      final original = tester.element(find.byType(ReadingParagraph));
      expect(await tester.runAsync(readingPixels), 0);
      await show('とうきょう');
      expect(tester.element(find.byType(ReadingParagraph)), same(original));
      expect(await tester.runAsync(readingPixels), greaterThan(0));
      await show(null);
      expect(await tester.runAsync(readingPixels), 0);
    },
  );
  testWidgets(
    'Flet control preserves ordinary text off and consumes a late wire update',
    (tester) async {
      final backend = FletBackend(
        pageUri: Uri.parse('http://127.0.0.1/'),
        assetsDir: '',
        multiView: false,
        extensions: [Extension()],
      );
      final control = Control.fromMap({
        '_i': 3,
        '_c': 'PuriReadingText',
        'value': '西安見。',
        'max_lines': 1,
        'size': 25.0,
        'font_family': font,
        'color': '#ffffff',
      }, backend);
      await tester.pumpWidget(
        ChangeNotifierProvider<FletBackend>.value(
          value: backend,
          child: material.MaterialApp(
            home: material.Scaffold(
              body: Center(child: ControlWidget(control: control)),
            ),
          ),
        ),
      );
      expect(find.text('西安見。'), findsOneWidget);
      control.properties.addAll({
        'reserve_readings': true,
        'reading_size': 18.0,
        'reading_band': 25,
        'reading_runs': [
          ['西安', "xī'ān"],
          ['見。', null],
        ],
      });
      control.notifyListeners();
      await tester.pump();
      final caption = tester.widget<ReadingParagraph>(
        find.byType(ReadingParagraph),
      );
      expect(caption.runs, [('西安', "xī'ān"), ('見。', null)]);
      expect(caption.style.fontFamily, font);
      expect(caption.style.color, const Color(0xffffffff));
      expect(caption.maxLines, 1);
      await tester.pumpWidget(const SizedBox.shrink());
      backend.dispose();
    },
  );
  testWidgets(
    'fixed slot retains absolute base rails across late guides and secondary-priority pressure',
    (tester) async {
      const width = 260;
      const frame = ValueKey('fixed-caption-frame');
      var presentations = 0;
      ReadingParagraph role(
        bool main,
        bool guided, {
        bool pending = false,
        bool short = false,
      }) {
        final base = !main
            ? '口'
            : short
            ? '田'
            : '田\n田';
        return ReadingParagraph(
          text: base,
          runs: !guided || pending
              ? const []
              : main
              ? short
                    ? const [('田', 'H')]
                    : const [('田', 'HH'), ('\n', null), ('田', 'HH')]
              : const [('口', 'HHH')],
          style: TextStyle(
            fontFamily: font,
            height: 1.24,
            fontSize: main ? 36.9 : 25,
            color: main ? const Color(0xffff0000) : const Color(0xff0000ff),
          ),
          align: TextAlign.center,
          maxLines: main ? 2 : 1,
          readingSize: main ? 22 : 18,
          readingBand: !guided
              ? 0
              : main
              ? 30
              : 25,
        );
      }

      Future<void> mount(
        int height,
        bool main,
        bool secondary, {
        bool pending = false,
        bool pendingMain = false,
        bool short = false,
        ReadingParagraph? overrideMain,
      }) => tester.pumpWidget(
        Directionality(
          textDirection: TextDirection.ltr,
          child: MediaQuery(
            data: const MediaQueryData(devicePixelRatio: 1),
            child: Center(
              child: RepaintBoundary(
                key: frame,
                child: SizedBox(
                  width: width.toDouble(),
                  height: height.toDouble(),
                  child: FixedCaptionSlot(
                    primary:
                        overrideMain ??
                        role(
                          true,
                          main,
                          pending: pending || pendingMain,
                          short: short,
                        ),
                    secondary: role(false, secondary, pending: pending),
                    wrapPrimary: (main, _) {
                      presentations++;
                      return main;
                    },
                  ),
                ),
              ),
            ),
          ),
        ),
      );

      Future<List<_InkBand>> observe(List<int> expected) =>
          _observeSlot(tester, frame, expected);

      void sameRails(List<_InkBand> actual, List<_InkBand> reference) {
        expect(
          actual.map((b) => (b.role, b.top, b.rgba.length)),
          reference.map((b) => (b.role, b.top, b.rgba.length)),
        );
      }

      void samePixels(List<_InkBand> actual, List<_InkBand> reference) {
        sameRails(actual, reference);
        expect(actual.map((b) => b.rgba), equals(reference.map((b) => b.rgba)));
      }

      await mount(163, true, false, pending: true, short: true);
      final shortPending = await observe([0, 1]);
      await mount(163, true, false, short: true);
      final shortReady = await observe([0, 0, 1]);
      sameRails([shortReady.first, shortReady.last], shortPending);
      samePixels([shortReady.last], [shortPending.last]);

      await mount(220, true, true, pending: true);
      final pending = await observe([0, 0, 1]);
      await mount(220, true, true);
      final both = await observe([0, 0, 0, 0, 1, 1]);
      sameRails([both[0], both[2], both[4]], pending);
      await mount(220, true, true, pending: true);
      await mount(220, true, true);
      samePixels(await _scanSlot(tester, frame), both);

      await mount(163, false, true);
      final secondary = await observe([0, 0, 1, 1]);
      await mount(163, true, false);
      final primary = await observe([0, 0, 0, 0, 1]);
      expect(
        primary.take(4).map((b) => b.rgba),
        equals(both.take(4).map((b) => b.rgba)),
      );

      await mount(163, true, true, pending: true);
      final pressure = await observe([0, 0, 1]);
      await mount(163, true, true, pendingMain: true);
      final firstReady = await observe([0, 0, 1, 1]);
      sameRails(firstReady.take(3).toList(), pressure);
      samePixels(firstReady.take(2).toList(), pressure.take(2).toList());
      final beforeSecond = presentations;
      await mount(163, true, true);
      for (var i = 0; i < 12 && presentations < beforeSecond + 2; i++) {
        await _scanSlot(tester, frame);
        await tester.pump();
      }
      expect(
        presentations,
        greaterThanOrEqualTo(beforeSecond + 2),
        reason: 'observe the resolved competing request, not the retained old frame',
      );
      final winning = await _scanSlot(tester, frame);
      samePixels(winning, firstReady);
      expect(winning.map((b) => b.rgba), equals(secondary.map((b) => b.rgba)));

      final base = role(true, true);
      await mount(
        163,
        true,
        true,
        overrideMain: ReadingParagraph(
          text: base.text,
          runs: [(base.text, 'HH')],
          style: base.style,
          readingSize: base.readingSize,
          readingBand: base.readingBand,
          align: base.align,
          maxLines: 2,
        ),
      );
      final recovered = await observe([0, 0, 1, 1]);
      expect(
        recovered.map((b) => b.rgba),
        equals(secondary.map((b) => b.rgba)),
      );
    },
  );
  for (final tiny in [false, true]) {
    testWidgets(
      '${tiny ? "Tiny" : "Normal"}: two Japanese rows keep complete phase-matched base stocks on the first rails',
      (tester) async {
        const key = ValueKey('stock-compared-slot');
        const width = 384;
        const units = [('学校', 'がっこう'), ('東京', 'とうきょう')];
        const translation = 'Meet at school.';
        final secondary = ReadingParagraph(
          text: translation,
          runs: const [],
          style: TextStyle(
            fontFamily: font,
            height: 1.24,
            fontSize: tiny ? 12 : 25,
            color: const Color(0xff0000ff),
          ),
          readingSize: 18,
          readingBand: 0,
          maxLines: 1,
          align: TextAlign.center,
        );
        ReadingParagraph primary(bool ready) => ReadingParagraph(
          text: '学校\n東京',
          runs: ready ? [units[0], ('\n', null), units[1]] : const [],
          style: TextStyle(
            fontFamily: font,
            height: 1.24,
            fontSize: tiny ? 18 : 36.9,
            color: const Color(0xffff0000),
          ),
          readingSize: tiny ? 18 : 22,
          readingBand: tiny ? 25 : 30,
          maxLines: 2,
          align: TextAlign.center,
        );
        var presentations = 0;
        Future<void> mount(double height, bool ready) => tester.pumpWidget(
          Directionality(
            textDirection: TextDirection.ltr,
            child: MediaQuery(
              data: const MediaQueryData(devicePixelRatio: 1),
              child: Center(
                child: RepaintBoundary(
                  key: key,
                  child: SizedBox(
                    width: width.toDouble(),
                    height: height,
                    child: FixedCaptionSlot(
                      primary: primary(ready),
                      secondary: secondary,
                      wrapPrimary: (child, _) {
                        presentations++;
                        return child;
                      },
                    ),
                  ),
                ),
              ),
            ),
          ),
        );
        final plain = [
          for (final u in units)
            await _rowStock(
              tester,
              primary(false),
              u.$1,
              null,
              width,
              split: true,
            ),
          await _rowStock(
            tester,
            secondary,
            translation,
            null,
            width,
            split: false,
          ),
        ];
        final annotated = [
          for (final u in units)
            await _rowStock(tester, primary(true), u.$1, u, width, split: true),
          plain.last,
        ];
        final labels = [
          for (final u in units)
            await _rowStock(
              tester,
              primary(true),
              u.$1,
              u,
              width,
              split: true,
              guide: true,
            ),
        ];
        Future<void> check(double height, bool show) async {
          await mount(height, false);
          final pending = await _observeSlot(tester, key, [0, 0, 1]);
          final rails = [
            for (var i = 0; i < 3; i++) pending[i].top + plain[i].up,
          ];
          for (var i = 0; i < 3; i++)
            expect(pending[i].rgba, orderedEquals(plain[i].rgba));
          final before = presentations;
          await mount(height, true);
          for (var i = 0; i < 12 && presentations < before + 2; i++) {
            await _scanSlot(tester, key);
            await tester.pump();
          }
          if (show) {
            expect(presentations, greaterThanOrEqualTo(before + 2));
          } else {
            final minInk = [
              ...annotated,
              ...labels,
            ].fold<int>(0, (s, b) => s + b.rgba.length ~/ (4 * width));
            expect(minInk + 2 * 2 + 2 * 2 + 2 + 3, greaterThan(height));
          }
          final ready = await _scanSlot(tester, key);
          expect(ready.map((b) => b.role), show ? [0, 0, 0, 0, 1] : [0, 0, 1]);
          final bases = show ? [ready[0], ready[2], ready[4]] : ready;
          for (var i = 0; i < 3; i++) {
            final stock = (show ? annotated : plain)[i];
            expect(bases[i].top + stock.up, rails[i]);
            expect(bases[i].rgba, orderedEquals(stock.rgba));
          }
          if (show) {
            for (var i = 0; i < 2; i++) {
              final label = ready[2 * i + 1];
              expect(label.rgba, orderedEquals(labels[i].rgba));
              expect(
                label.top -
                    (bases[i].top + bases[i].rgba.length ~/ (4 * width)),
                greaterThanOrEqualTo(2),
              );
              expect(
                bases[i + 1].top -
                    (label.top + label.rgba.length ~/ (4 * width)),
                greaterThanOrEqualTo(i == 0 ? 2 : 3),
              );
            }
          }
          final repeat = await _scanSlot(tester, key);
          expect(
            repeat.map((b) => (b.role, b.top)),
            ready.map((b) => (b.role, b.top)),
          );
          expect(repeat.map((b) => b.rgba), equals(ready.map((b) => b.rgba)));
        }

        await check(tiny ? 78 : 163, !tiny);
        if (!tiny) await check(135, false);
      },
    );
  }
  testWidgets(
    'Tiny two plain English rows leave room for the complete Japanese secondary guide on the first rails',
    (tester) async {
      const width = 384, height = 78, key = ValueKey('tiny-secondary-rails');
      const english = ['We can meet', 'at school today.'];
      const unit = ('学校', 'がっこう');
      final primary = ReadingParagraph(
        text: english.join('\n'),
        runs: const [],
        style: const TextStyle(
          fontFamily: font,
          fontSize: 18,
          height: 1.24,
          fontWeight: FontWeight.w600,
          color: Color(0xffff0000),
        ),
        readingSize: 18,
        readingBand: 0,
        maxLines: 2,
        align: TextAlign.center,
      );
      ReadingParagraph secondary(bool ready) => ReadingParagraph(
        text: unit.$1,
        runs: ready ? [unit] : const [],
        style: const TextStyle(
          fontFamily: font,
          fontSize: 12,
          height: 1.24,
          fontWeight: FontWeight.w500,
          color: Color(0xff0000ff),
        ),
        readingSize: 18,
        readingBand: 25,
        maxLines: 1,
        align: TextAlign.center,
      );
      Future<void> mount(bool ready) => tester.pumpWidget(
        Directionality(
          textDirection: TextDirection.ltr,
          child: MediaQuery(
            data: const MediaQueryData(devicePixelRatio: 1),
            child: Center(
              child: RepaintBoundary(
                key: key,
                child: SizedBox(
                  width: width.toDouble(),
                  height: height.toDouble(),
                  child: FixedCaptionSlot(
                    primary: primary,
                    secondary: secondary(ready),
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      final plain = [
        for (final text in english)
          await _rowStock(tester, primary, text, null, width, split: true),
        await _rowStock(
          tester,
          secondary(false),
          unit.$1,
          null,
          width,
          split: false,
        ),
      ];
      final annotated = await _rowStock(
        tester,
        secondary(true),
        unit.$1,
        unit,
        width,
        split: false,
      );
      final label = await _rowStock(
        tester,
        secondary(true),
        unit.$1,
        unit,
        width,
        split: false,
        guide: true,
      );
      await mount(false);
      final before = await _observeSlot(tester, key, [0, 0, 1]);
      final rails = [for (var i = 0; i < 3; i++) before[i].top + plain[i].up];
      for (var i = 0; i < 3; i++)
        expect(before[i].rgba, orderedEquals(plain[i].rgba));
      await mount(true);
      final after = await _observeSlot(tester, key, [0, 0, 1, 1]);
      for (var i = 0; i < 3; i++) {
        final stock = i == 2 ? annotated : plain[i];
        expect(after[i].top + stock.up, rails[i]);
        expect(after[i].rgba, orderedEquals(stock.rgba));
      }
      expect(after.last.rgba, orderedEquals(label.rgba));
      int bottom(_InkBand b) => b.top + b.rgba.length ~/ (4 * width);
      expect(after.first.top, greaterThanOrEqualTo(2));
      expect(after[1].top - bottom(after[0]), greaterThanOrEqualTo(2));
      final pendingRoleGap = before[2].top - bottom(before[1]);
      expect(
        pendingRoleGap,
        inInclusiveRange(0, 2),
        reason: 'The existing base-only boundary is tighter than a new inter-role guide boundary.',
      );
      expect(after[2].top - bottom(after[1]), pendingRoleGap);
      expect(after[3].top - bottom(after[2]), greaterThanOrEqualTo(2));
      expect(height - bottom(after.last), greaterThanOrEqualTo(2));
    },
  );
  testWidgets(
    'one physical pixel distinguishes complete guide from genuinely unfit at a reserved rail',
    (tester) async {
      const key = ValueKey('exact-capacity-slot'), width = 260;
      const unit = ('学校', 'がっこう');
      final primary = caption([unit], lines: 1, base: 36.9, reading: 22);
      final pending = ReadingParagraph(
        text: primary.text,
        style: primary.style,
        runs: const [],
        readingSize: 22,
        readingBand: primary.readingBand,
        maxLines: 1,
        align: primary.align,
      );
      final plain = await _rowStock(
        tester,
        pending,
        unit.$1,
        null,
        width,
        split: false,
      );
      final base = await _rowStock(
        tester,
        primary,
        unit.$1,
        unit,
        width,
        split: false,
      );
      final guide = await _rowStock(
        tester,
        primary,
        unit.$1,
        unit,
        width,
        split: false,
        guide: true,
      );
      Future<void> mount(int h, bool ready) => tester.pumpWidget(
        Directionality(
          textDirection: TextDirection.ltr,
          child: MediaQuery(
            data: const MediaQueryData(devicePixelRatio: 1),
            child: Center(
              child: RepaintBoundary(
                key: key,
                child: SizedBox(
                  width: width.toDouble(),
                  height: h.toDouble(),
                  child: FixedCaptionSlot(primary: ready ? primary : pending),
                ),
              ),
            ),
          ),
        ),
      );
      final baseHeight = base.rgba.length ~/ (4 * width);
      final guideHeight = guide.rgba.length ~/ (4 * width);
      for (final (panel, expectedSpare) in [(66, 0), (65, -1)]) {
        await mount(panel, false);
        final first = (await _scanSlot(tester, key)).single;
        expect(first.rgba, orderedEquals(plain.rgba));
        final rail = first.top + plain.up;
        final guideTop = rail - base.up + baseHeight + 2;
        final spare = panel - 2 - guideTop - guideHeight;
        expect(spare, expectedSpare);

        await mount(panel, true);
        if (spare == 0) {
          final fitted = await _observeSlot(tester, key, [1, 1]);
          expect(fitted.first.top + base.up, rail);
          expect(fitted.first.rgba, orderedEquals(base.rgba));
          expect(fitted.last.top, guideTop);
          expect(fitted.last.rgba, orderedEquals(guide.rgba));
        } else {
          for (var i = 0; i < 12; i++) {
            await _scanSlot(tester, key);
            await tester.pump();
          }
          final kept = (await _scanSlot(tester, key)).single;
          expect(kept.top + plain.up, rail);
          expect(kept.rgba, orderedEquals(plain.rgba));
        }
      }
    },
  );
  testWidgets(
    'a lower card promoted to the upper slot keeps its ready guide on the first moving frame',
    (tester) async {
      const frame = ValueKey('promoted-guide');
      final backend = FletBackend(
        pageUri: Uri.parse('http://127.0.0.1/'),
        assetsDir: '',
        multiView: false,
        extensions: [Extension()],
      );
      Map<String, dynamic> slot(int id) => {
        '_i': id,
        '_c': 'PuriCaptionSlot',
        'compact': true,
        'width': 260,
        'height': 220,
        'controls': [
          {
            '_i': id + 1,
            '_c': 'Container',
            'width': 260,
            'height': 100,
            'content': {
              '_i': id + 2,
              '_c': 'PuriReadingText',
              'font_family': font,
              'size': 36.9,
              'color': '#ff0000',
              'text_align': 'center',
              'max_lines': 2,
              'value': '田',
              'reserve_readings': true,
              'reading_size': 22,
              'reading_band': 30,
              'reading_runs': [
                ['田', 'HH'],
              ],
            },
          },
        ],
      };
      final column = Control.fromMap({
        '_i': 1,
        '_c': 'PuriCaptionColumn',
        'width': 260,
        'height': 450,
        'turns': [
          [1, 0, null],
          [2, 230, null],
        ],
        'controls': [
          {'_i': 3, '_c': 'Container'},
          slot(10),
        ],
      }, backend);
      await tester.pumpWidget(
        ChangeNotifierProvider<FletBackend>.value(
          value: backend,
          child: material.MaterialApp(
            home: material.Scaffold(
              body: MediaQuery(
                data: const MediaQueryData(devicePixelRatio: 1),
                child: Center(
                  child: RepaintBoundary(
                    key: frame,
                    child: ControlWidget(control: column),
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      final before = await _observeSlot(tester, frame, [0, 0]);
      column.properties['turns'] = [
        [2, 0, null],
        [3, 230, null],
      ];
      column.properties['controls'] = [
        Control.fromMap(slot(20), backend),
        Control.fromMap({'_i': 30, '_c': 'Container'}, backend),
      ];
      column.notifyListeners();
      await tester.pump();
      final after = await _scanSlot(tester, frame);
      expect(after.map((b) => b.top), before.map((b) => b.top));
      expect(after.map((b) => b.rgba), equals(before.map((b) => b.rgba)));
      await tester.pumpWidget(const SizedBox.shrink());
      backend.dispose();
    },
  );
  testWidgets(
    'Flet legacy main slide carries its guide but not the secondary role',
    (tester) async {
      const frame = ValueKey('legacy-main-slide');
      final backend = FletBackend(
        pageUri: Uri.parse('http://127.0.0.1/'),
        assetsDir: '',
        multiView: false,
        extensions: [Extension()],
      );
      final control = Control.fromMap({
        '_i': 1,
        '_c': 'PuriCaptionSlot',
        'compact': true,
        'width': 260,
        'height': 220,
        'controls': [
          for (var i = 0; i < 2; i++)
            {
              '_i': 2 + 2 * i,
              '_c': 'Container',
              'height': i == 0 ? 100 : 32,
              'width': 260,
              'content': {
                '_i': 3 + 2 * i,
                '_c': 'PuriReadingText',
                'font_family': font,
                'size': i == 0 ? 36.9 : 25,
                'color': i == 0 ? '#ff0000' : '#0000ff',
                'text_align': 'center',
                'max_lines': i == 0 ? 2 : 1,
                'value': i == 0 ? '田' : '口',
                'reserve_readings': true,
                'reading_size': i == 0 ? 22 : 18,
                'reading_band': i == 0 ? 30 : 25,
                'reading_runs': [
                  [i == 0 ? '田' : '口', 'HH'],
                ],
              },
            },
        ],
      }, backend);
      await tester.pumpWidget(
        ChangeNotifierProvider<FletBackend>.value(
          value: backend,
          child: material.MaterialApp(
            home: material.Scaffold(
              body: MediaQuery(
                data: const MediaQueryData(devicePixelRatio: 1),
                child: Center(
                  child: RepaintBoundary(
                    key: frame,
                    child: ControlWidget(control: control),
                  ),
                ),
              ),
            ),
          ),
        ),
      );
      final before = await _observeSlot(tester, frame, [0, 0, 1, 1]);
      final main = control.children('controls').first;
      main.properties['offset'] = {
        'x': 0,
        'y': -4 / 100,
        'transform_hit_tests': false,
      };
      main.notifyListeners();
      await tester.pump();
      final after = await _scanSlot(tester, frame);
      expect(
        after.map((b) => b.top),
        before.map((b) => b.top - (b.role == 0 ? 4 : 0)),
      );
      expect(after.map((b) => b.rgba), equals(before.map((b) => b.rgba)));
      await tester.pumpWidget(const SizedBox.shrink());
      backend.dispose();
    },
  );
  test('approved two-line height fits wrapped primary pairs at each preset and fallback', () {
    for (final base in [20.0, 29.0, 35.0, 41.0, 50.0, 56.0]) {
      final reading = (base * 22 / 41).clamp(18.0, double.infinity);
      final p = caption(
        [('学校', 'がっこう'), ('東京', 'とうきょう')],
        base: base,
        reading: reading,
      );
      final single = layout(p, 500);
      final width =
          single.paragraph.inlinePlaceholderBoxes!.first.toRect().width + 2;
      single.dispose();
      final height = 2 * ((base * 1.24).ceilToDouble() + p.readingBand);
      final result = ReadingLayout(
        p,
        BoxConstraints(maxWidth: width, maxHeight: height),
        TextDirection.ltr,
        TextScaler.noScaling,
        null,
      );
      expect(result.lines, hasLength(2), reason: '$base');
      expect(result.size.height, lessThanOrEqualTo(height));
      result.dispose();
    }
  });
  testWidgets(
    'line budget paints exactly the visible complete units and truncation marker',
    (tester) async {
      const frame = ValueKey('budget-frame');
      Future<List<int>> pixels(
        List<ReadingRun> runs,
        int lines,
        double width,
      ) async {
        await tester.pumpWidget(
          Directionality(
            textDirection: TextDirection.ltr,
            child: MediaQuery(
              data: const MediaQueryData(),
              child: Center(
                child: RepaintBoundary(
                  key: frame,
                  child: SizedBox(
                    width: width,
                    child: caption(runs, lines: lines),
                  ),
                ),
              ),
            ),
          ),
        );
        final surface = tester.renderObject<RenderRepaintBoundary>(
          find.byKey(frame),
        );
        return (await tester.runAsync(() async {
          final image = await surface.toImage();
          final data = (await image.toByteData(
            format: ui.ImageByteFormat.rawRgba,
          ))!;
          image.dispose();
          return data.buffer.asUint8List(
            data.offsetInBytes,
            data.lengthInBytes,
          );
        }))!;
      }

      const a = ('같이', 'gachi');
      const b = ('학교', 'hakgyo');
      const c = ('東京', 'とうきょう');
      const mark = ('…', null);
      const newline = ('\n', null);
      for (final separator in [
        '\r',
        '\n',
        '\r\n',
        '\u0085',
        '\u2028',
        '\u2029',
      ]) {
        expect(
          await pixels([a, (separator, null), b], 1, 210),
          await pixels([a, mark], 1, 210),
          reason: 'one line, hard break',
        );
      }
      expect(
        await pixels([a, newline, b, newline, c], 2, 210),
        await pixels([a, newline, b, mark], 2, 210),
        reason: 'two lines, hard break',
      );
      expect(
        await pixels([a, b, c], 2, 90),
        await pixels([a, newline, b, mark], 2, 90),
        reason: 'width wraps before the last complete pair',
      );
      expect(
        await pixels([a, b], 1, 90),
        await pixels([a, mark], 1, 90),
        reason: 'one-line width overflow',
      );
      expect(
        await pixels([('같이', null), newline, b], 1, 210),
        await pixels([('같이…', null)], 1, 210),
        reason: 'reserved band before annotation',
      );
      expect(
        await pixels(
          [
            ('á👩‍🚀', 'a reading wider than the entire fresh line'),
            newline,
            b,
          ],
          1,
          160,
        ),
        await pixels([('á👩‍🚀…', null)], 1, 160),
        reason: 'oversize pair retains shaped graphemes',
      );
      final fits = await pixels([a], 1, 210);
      expect(
        fits,
        await pixels([a], 2, 210),
        reason: 'fitting source does not change at budget',
      );
      expect(
        fits,
        isNot(await pixels([a, mark], 1, 210)),
        reason: 'actual marker ink must differ',
      );
    },
  );
  testWidgets(
    'select-all on truncated mixed caption copies full original not marker',
    (tester) async {
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      String? copied;
      messenger.setMockMethodCallHandler(SystemChannels.platform, (call) async {
        if (call.method == 'Clipboard.setData') copied = call.arguments['text'];
        return call.method == 'Clipboard.hasStrings'
            ? {'value': copied != null}
            : null;
      });
      addTearDown(
        () => messenger.setMockMethodCallHandler(SystemChannels.platform, null),
      );
      final mixed = caption([
        ('אב', null),
        ('学校', 'がっこう'),
        ('東京', 'とうきょう'),
        ('גד\u0085👩‍🚀\r\n原文', null),
      ], lines: 1);
      await tester.pumpWidget(
        material.MaterialApp(
          home: material.Scaffold(
            body: Center(
              child: material.SelectionArea(
                child: SizedBox(width: 320, child: mixed),
              ),
            ),
          ),
        ),
      );
      await tester.tap(find.byType(ReadingParagraph));
      await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
      await tester.sendKeyEvent(LogicalKeyboardKey.keyA);
      await tester.sendKeyEvent(LogicalKeyboardKey.keyC);
      await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
      await tester.pump();
      expect(copied, 'אב学校東京גד\u0085👩‍🚀\r\n原文');
      await tester.pumpWidget(const SizedBox.shrink());
    },
    variant: TargetPlatformVariant.only(TargetPlatform.windows),
  );
  testWidgets(
    'source selection survives late reflow and copies only shaped base graphemes',
    (tester) async {
      const source = '東京 é👩‍🚀 VR';
      const tail = ' é👩‍🚀 VR';
      final focus = FocusNode();
      addTearDown(focus.dispose);
      String? copied;
      final messenger =
          TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
      messenger.setMockMethodCallHandler(SystemChannels.platform, (call) async {
        if (call.method == 'Clipboard.setData') copied = call.arguments['text'];
        return call.method == 'Clipboard.hasStrings'
            ? {'value': copied != null}
            : null;
      });
      addTearDown(
        () => messenger.setMockMethodCallHandler(SystemChannels.platform, null),
      );
      Future<void> keys(LogicalKeyboardKey key) async {
        await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
        await tester.sendKeyEvent(key);
        await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
        await tester.pump();
      }

      Future<void> drag(Offset start, Offset end) async {
        final mouse = await tester.startGesture(
          start,
          kind: PointerDeviceKind.mouse,
        );
        await mouse.moveTo(end);
        await tester.pump();
        await mouse.up();
        await tester.pump();
      }

      Future<Offset> show(ReadingParagraph paragraph) async {
        await tester.pumpWidget(
          material.MaterialApp(
            home: material.Scaffold(
              body: Center(
                child: material.SelectionArea(
                  focusNode: focus,
                  child: SizedBox(width: 320, child: paragraph),
                ),
              ),
            ),
          ),
        );
        await tester.pump();
        return tester.getTopLeft(find.byType(ReadingParagraph));
      }

      final pending = caption([(source, null)]);
      final origin = await show(pending);
      final plain = layout(pending, 320);
      Offset caret(TextPainter p, int i) =>
          p.getOffsetForCaret(TextPosition(offset: i), Rect.zero) +
          const Offset(0, 10);
      await drag(
        origin + caret(plain.paragraph, 1),
        origin + caret(plain.paragraph, '東京 é👩‍🚀'.length),
      );
      await keys(LogicalKeyboardKey.keyC);
      expect(copied, '京 é👩‍🚀');
      final ready = caption([('東京', 'とうきょう'), (tail, null)]);
      final after = await show(ready);
      copied = null;
      await keys(LogicalKeyboardKey.keyC);
      expect(copied, '京 é👩‍🚀');
      final decorated = layout(ready, 320);
      final pair = decorated.paragraph.inlinePlaceholderBoxes!.single.toRect();
      final base = TextPainter(
        text: TextSpan(text: '東京', style: ready.style),
        textDirection: TextDirection.ltr,
      )..layout();
      final atPair = after + Offset(pair.center.dx - base.width / 2, pair.top);
      await drag(atPair + caret(base, 0), atPair + caret(base, 1));
      await keys(LogicalKeyboardKey.keyC);
      expect(copied, '東');
      final tailStart = decorated.paragraph.plainText.indexOf(tail);
      await drag(
        atPair + caret(base, 1),
        after + caret(decorated.paragraph, tailStart + ' é👩‍🚀'.length),
      );
      await keys(LogicalKeyboardKey.keyC);
      expect(copied, '京 é👩‍🚀');
      await keys(LogicalKeyboardKey.keyA);
      await keys(LogicalKeyboardKey.keyC);
      expect(copied, source);
      base.dispose();
      decorated.dispose();
      plain.dispose();
      await tester.pumpWidget(const SizedBox.shrink());
    },
    variant: TargetPlatformVariant.only(TargetPlatform.windows),
  );
  for (final direction in TextDirection.values) {
    testWidgets(
      'mixed scripts keep native visual order, selection and copy in $direction',
      (tester) async {
        final focus = FocusNode();
        addTearDown(focus.dispose);
        String? copied;
        const frame = ValueKey('mixed-script-canvas');
        Future<Set<(int, int)>> baseInk(int height) async {
          final surface = tester.renderObject<RenderRepaintBoundary>(
            find.byKey(frame),
          );
          final image = await surface.toImage();
          final pixels = (await image.toByteData(
            format: ui.ImageByteFormat.rawRgba,
          ))!;
          final ink = <(int, int)>{};
          for (var y = 0; y < height; y++) {
            for (var x = 0; x < image.width; x++) {
              if (pixels.getUint8(4 * (y * image.width + x) + 3) > 127)
                ink.add((x, y));
            }
          }
          image.dispose();
          return ink;
        }

        final messenger =
            TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger;
        messenger.setMockMethodCallHandler(SystemChannels.platform, (
          call,
        ) async {
          if (call.method == 'Clipboard.setData')
            copied = call.arguments['text'];
          return call.method == 'Clipboard.hasStrings'
              ? {'value': copied != null}
              : null;
        });
        addTearDown(
          () =>
              messenger.setMockMethodCallHandler(SystemChannels.platform, null),
        );
        Future<void> key(LogicalKeyboardKey value) async {
          await tester.sendKeyDownEvent(LogicalKeyboardKey.controlLeft);
          await tester.sendKeyEvent(value);
          await tester.sendKeyUpEvent(LogicalKeyboardKey.controlLeft);
          await tester.pump();
        }

        Future<Offset> show(ReadingParagraph text) async {
          await tester.pumpWidget(
            material.MaterialApp(
              home: material.Scaffold(
                body: Directionality(
                  textDirection: direction,
                  child: Center(
                    child: material.SelectionArea(
                      focusNode: focus,
                      child: SizedBox(
                        width: 500,
                        child: RepaintBoundary(key: frame, child: text),
                      ),
                    ),
                  ),
                ),
              ),
            ),
          );
          await tester.pump();
          return tester.getTopLeft(find.byType(ReadingParagraph));
        }

        for (final runs in <List<ReadingRun>>[
          [('אב', null), ('学校', 'がっこう'), ('東京', 'とうきょう'), ('גד', null)],
          [('جد', null), ('서울', 'seoul'), ('中国', 'zhōng'), ('אב', null)],
        ]) {
          final ready = caption(runs, reading: 8);
          final source = ready.text;
          final origin = await show(caption([(source, null)], reading: 8));
          final reference = TextPainter(
            text: TextSpan(text: source, style: ready.style),
            textDirection: direction,
            textAlign: TextAlign.center,
          )..layout(minWidth: 500, maxWidth: 500);
          addTearDown(reference.dispose);
          final plainInk = (await tester.runAsync(
            () => baseInk(reference.height.floor()),
          ))!;
          await show(ready);
          final annotatedInk = (await tester.runAsync(
            () => baseInk(reference.height.floor()),
          ))!;
          expect(plainInk, isNotEmpty);
          for (final (expected, actual) in [
            (plainInk, annotatedInk),
            (annotatedInk, plainInk),
          ]) {
            expect(actual, isNotEmpty);
            final unaligned = expected.where((p) {
              for (var dx = -1; dx <= 1; dx++) {
                for (var dy = -1; dy <= 1; dy++) {
                  if (actual.contains((p.$1 + dx, p.$2 + dy))) return false;
                }
              }
              return true;
            });
            expect(
              unaligned,
              isEmpty,
              reason: 'original base glyphs moved in $source',
            );
          }
          await show(caption([(source, null)], reading: 8));
          Future<void> selectGlyph(int i) async {
            final box = reference
                .getBoxesForSelection(
                  TextSelection(baseOffset: i, extentOffset: i + 1),
                )
                .single;
            final mid = (box.top + box.bottom) / 2;
            final left = origin + Offset(box.left + 1, mid);
            final right = origin + Offset(box.right - 1, mid);
            final ltr = box.direction == TextDirection.ltr;
            final mouse = await tester.startGesture(
              ltr ? left : right,
              kind: PointerDeviceKind.mouse,
            );
            await mouse.moveTo(ltr ? right : left);
            await mouse.up();
            await tester.pump();
            copied = null;
            await key(LogicalKeyboardKey.keyC);
            expect(
              copied,
              source.substring(i, i + 1),
              reason: 'visual glyph $i in $source',
            );
            await tester.pump(const Duration(milliseconds: 600));
          }

          await selectGlyph(3);
          await show(ready);
          copied = null;
          await key(LogicalKeyboardKey.keyC);
          expect(copied, source.substring(3, 4));
          for (var i = 0; i < source.length; i++) {
            await selectGlyph(i);
          }
          await key(LogicalKeyboardKey.keyA);
          await key(LogicalKeyboardKey.keyC);
          expect(copied, source);
        }
        await tester.pumpWidget(const SizedBox.shrink());
      },
      variant: TargetPlatformVariant.only(TargetPlatform.windows),
    );
  }
}
