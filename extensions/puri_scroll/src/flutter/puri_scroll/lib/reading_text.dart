import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flet/flet.dart';
import 'package:flet/src/controls/column.dart';
import 'package:flet/src/controls/text.dart';
import 'package:flutter/foundation.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

part 'caption_slot.dart';
part 'reading_selection.dart';

typedef ReadingRun = (String, String?);

class CaptionSlotControl extends StatelessWidget {
  const CaptionSlotControl({super.key, required this.control});
  final Control control;

  @override
  Widget build(BuildContext context) {
    if (!control.getBool('compact', false)!)
      return ColumnControl(control: control);
    final regions = control.children('controls', visibleOnly: false);
    final texts = [for (final region in regions) region.child('content')!];
    return LayoutControl(
      control: control,
      child: ListenableBuilder(
        listenable: Listenable.merge([...regions, ...texts]),
        builder: (context, _) {
          ReadingParagraph role(int i) => ReadingTextControl.paragraphOf(
            context,
            texts[i],
            ReadingTextControl.runsOf(texts[i]),
          );
          return FixedCaptionSlot(
            primary: role(0),
            secondary: regions.length > 1 && regions[1].visible
                ? role(1)
                : null,
            wrapPrimary: (child, size) => Align(
              alignment: Alignment.topCenter,
              child: LayoutControl(
                control: regions.first,
                child: OverflowBox(
                  alignment: Alignment.topCenter,
                  minWidth: size.width,
                  maxWidth: size.width,
                  minHeight: size.height,
                  maxHeight: size.height,
                  child: child,
                ),
              ),
            ),
          );
        },
      ),
    );
  }
}

class ReadingTextControl extends StatelessWidget {
  const ReadingTextControl({super.key, required this.control});
  final Control control;

  static List<ReadingRun> runsOf(Control control) =>
      control.getList<ReadingRun>('reading_runs', (e) {
        final pair = e as List;
        return (pair[0] as String, pair[1] as String?);
      }) ??
      const <ReadingRun>[];

  static ReadingParagraph paragraphOf(
    BuildContext context,
    Control control,
    List<ReadingRun> runs,
  ) {
    final base = control.getString('value', '')!;
    final style = DefaultTextStyle.of(context).style
        .merge(control.getTextStyle('style', Theme.of(context)))
        .copyWith(
          fontSize: control.getDouble('size'),
          fontFamily: control.getString('font_family'),
          fontWeight: parseFontWeight(control.getString('weight')),
          color: control.getColor('color', context),
        );
    return ReadingParagraph(
      text: base,
      runs: runs,
      style: style,
      readingSize: control.getDouble('reading_size', 14)!,
      readingBand:
          control.getBool('reserve_readings', false)! || runs.isNotEmpty
          ? control.getDouble('reading_band', 18)!
          : 0,
      align: control.getTextAlign('text_align', TextAlign.start)!,
      maxLines: control.getInt('max_lines'),
    );
  }

  @override
  Widget build(BuildContext context) {
    final reserve = control.getBool('reserve_readings', false)!;
    final runs = runsOf(control);
    final selectable = control.getBool('selectable', false)!;
    final hasRegistrar = SelectionContainer.maybeOf(context) != null;
    if (!reserve && runs.isEmpty) {
      return TextControl(control: control);
    }
    Widget child = paragraphOf(context, control, runs);
    if (selectable && !hasRegistrar) child = SelectionArea(child: child);
    return LayoutControl(control: control, child: child);
  }
}

class ReadingParagraph extends StatefulWidget {
  const ReadingParagraph({
    super.key,
    required this.text,
    required this.runs,
    required this.style,
    required this.readingSize,
    required this.readingBand,
    required this.align,
    this.maxLines,
  });
  final String text;
  final List<ReadingRun> runs;
  final TextStyle style;
  final double readingSize;
  final double readingBand;
  final TextAlign align;
  final int? maxLines;

  @override
  State<ReadingParagraph> createState() => _ReadingParagraphState();
}

class _ReadingParagraphState extends State<ReadingParagraph> {
  ReadingLayout? _layout;
  (BoxConstraints, TextDirection, TextScaler, Locale?)? _constraints;

  @override
  void didUpdateWidget(ReadingParagraph oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.text != oldWidget.text ||
        widget.style != oldWidget.style ||
        widget.readingSize != oldWidget.readingSize ||
        widget.align != oldWidget.align ||
        widget.readingBand != oldWidget.readingBand ||
        widget.maxLines != oldWidget.maxLines ||
        !listEquals(widget.runs, oldWidget.runs)) {
      _constraints = null;
    }
  }

  @override
  void dispose() {
    _layout?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final direction = Directionality.of(context);
    final scaler = MediaQuery.textScalerOf(context);
    final locale = Localizations.maybeLocaleOf(context);
    return LayoutBuilder(
      builder: (context, box) {
        final constraints = (box, direction, scaler, locale);
        if (constraints != _constraints) {
          _layout?.dispose();
          _layout = ReadingLayout(widget, box, direction, scaler, locale);
          _constraints = constraints;
        }
        final layout = _layout!;
        final registrar = SelectionContainer.maybeOf(context);
        if (registrar != null) {
          return _SelectableCaption(
            layout: layout,
            registrar: registrar,
            color:
                DefaultSelectionStyle.of(context).selectionColor ??
                const Color(0x663399ff),
          );
        }
        return Semantics(
          label: widget.text,
          child: CustomPaint(
            size: box.constrain(layout.size),
            painter: _ReadingPainter(layout),
          ),
        );
      },
    );
  }
}

class _Pair {
  static const directionMark = TextSpan(
    text: '\u200e',
    style: TextStyle(letterSpacing: 0),
  );
  static const displayLength = 3;
  const _Pair(this.base, this.reading, this.source, this.display, this.length);
  final TextPainter base;
  final TextPainter reading;
  final int source;
  final int display;
  final int length;
}

class ReadingLayout {
  static final _mandatoryBreak = RegExp(
    r'\r(?!\n)|[\u000b\u000c\u0085\u2028\u2029]',
  );

  static TextSpan _plainSpan(String text) =>
      TextSpan(text: text.replaceAll(_mandatoryBreak, '\n'));

  ReadingLayout(
    ReadingParagraph widget,
    BoxConstraints box,
    TextDirection direction,
    TextScaler scaler,
    Locale? locale, {
    bool singlePhysicalRow = false,
  }) : source = widget.text {
    TextPainter shaped(String text, TextStyle style) => TextPainter(
      text: TextSpan(text: text, style: style),
      textDirection: direction,
      textScaler: scaler,
      locale: locale,
      maxLines: 1,
    )..layout();
    final metric = shaped('国', widget.style);
    final readingStyle = widget.style.copyWith(
      fontSize: widget.readingSize,
      height: 1.15,
    );
    band =
        widget.readingBand *
        scaler.scale(widget.readingSize) /
        widget.readingSize;
    final lineHeight = metric.height + band;
    final heightLimit = box.maxHeight.isFinite
        ? math.max(1, (box.maxHeight / lineHeight).floor())
        : null;
    final limit = heightLimit == null
        ? widget.maxLines
        : widget.maxLines == null
        ? heightLimit
        : math.min(widget.maxLines!, heightLimit);
    metric.dispose();
    final spans = <InlineSpan>[];
    final dimensions = <PlaceholderDimensions>[];
    var sourceOffset = 0;
    var displayOffset = 0;
    for (final (text, reading) in widget.runs) {
      if (reading != null) {
        final base = shaped(text, widget.style);
        final label = shaped(reading, readingStyle);
        final width = math.max(base.width, label.width);
        if (width <= box.maxWidth) {
          pairs.add(
            _Pair(base, label, sourceOffset, displayOffset, text.length),
          );
          sourceOffset += text.length;
          displayOffset += _Pair.displayLength;
          dimensions.add(
            PlaceholderDimensions(
              size: Size(width, base.height),
              alignment: PlaceholderAlignment.baseline,
              baseline: TextBaseline.alphabetic,
              baselineOffset: base.computeDistanceToActualBaseline(
                TextBaseline.alphabetic,
              ),
            ),
          );
          spans.add(_Pair.directionMark);
          spans.add(
            const WidgetSpan(
              alignment: PlaceholderAlignment.baseline,
              baseline: TextBaseline.alphabetic,
              child: SizedBox.shrink(),
            ),
          );
          spans.add(_Pair.directionMark);
          continue;
        }
        base.dispose();
        label.dispose();
      }
      spans.add(_plainSpan(text));
      sourceOffset += text.length;
      displayOffset += text.length;
    }
    if (spans.isEmpty) spans.add(_plainSpan(widget.text));
    final minWidth = box.maxWidth.isFinite && widget.align == TextAlign.center
        ? box.maxWidth
        : box.minWidth;
    paragraph =
        TextPainter(
            text: TextSpan(style: widget.style, children: spans),
            textDirection: direction,
            textAlign: widget.align,
            locale: locale,
            textScaler: scaler,
            strutStyle: band == 0
                ? null
                : StrutStyle.fromTextStyle(
                    widget.style,
                    forceStrutHeight: true,
                  ),
            maxLines: limit,
          )
          ..setPlaceholderDimensions(dimensions)
          ..layout(
            minWidth: minWidth,
            maxWidth: singlePhysicalRow ? double.infinity : box.maxWidth,
          );
    var metrics = paragraph.computeLineMetrics();
    truncated = paragraph.didExceedMaxLines;
    if (truncated) {
      final last = metrics.last;
      final position = paragraph.getPositionForOffset(
        Offset(last.left + last.width / 2, last.baseline),
      );
      final upper = paragraph.getLineBoundary(position).end;
      final ends = <int>[0];
      var end = 0;
      units:
      for (final span in spans) {
        if (identical(span, _Pair.directionMark)) continue;
        if (span is TextSpan) {
          for (final grapheme in span.text!.characters) {
            end += grapheme.length;
            if (end > upper) break units;
            ends.add(end);
          }
        } else {
          end += _Pair.displayLength;
          if (end > upper) break;
          ends.add(end);
        }
      }
      void layoutPrefix(int end) {
        final prefix = <InlineSpan>[];
        var remaining = end;
        var placeholders = 0;
        for (final span in spans) {
          if (remaining == 0) break;
          if (span is TextSpan) {
            final text = span.text!;
            if (remaining < text.length) {
              prefix.add(
                TextSpan(text: text.substring(0, remaining), style: span.style),
              );
              break;
            }
            remaining -= text.length;
          } else {
            placeholders++;
            remaining--;
          }
          prefix.add(span);
        }
        prefix.add(const TextSpan(text: '…'));
        paragraph
          ..text = TextSpan(style: widget.style, children: prefix)
          ..setPlaceholderDimensions(dimensions.sublist(0, placeholders))
          ..layout(minWidth: minWidth, maxWidth: box.maxWidth);
        _visibleEnd = end;
      }

      var low = 0;
      var high = ends.length - 1;
      layoutPrefix(ends[high]);
      if (paragraph.didExceedMaxLines) {
        while (low < high) {
          final mid = (low + high + 1) ~/ 2;
          layoutPrefix(ends[mid]);
          if (paragraph.didExceedMaxLines) {
            high = mid - 1;
          } else {
            low = mid;
          }
        }
        if (_visibleEnd != ends[low]) layoutPrefix(ends[low]);
      }
      metrics = paragraph.computeLineMetrics();
    }
    lines = metrics;
    size = Size(paragraph.width, paragraph.height + lines.length * band);
  }

  final String source;
  late final TextPainter paragraph;
  late final bool truncated;
  int? _visibleEnd;
  late final List<LineMetrics> lines;
  late final double band;
  late final Size size;
  final pairs = <_Pair>[];

  void paint(Canvas canvas, Size viewport) {
    canvas.save();
    canvas.clipRect(Offset.zero & viewport);
    final boxes = paragraph.inlinePlaceholderBoxes!;
    var pair = 0;
    var top = 0.0;
    for (var i = 0; i < lines.length; i++) {
      final bottom = i + 1 == lines.length
          ? paragraph.height
          : lines[i + 1].baseline - lines[i + 1].ascent;
      final dy = i * band;
      canvas.save();
      canvas.translate(0, dy);
      canvas.clipRect(Rect.fromLTRB(0, top, viewport.width, bottom));
      paragraph.paint(canvas, Offset.zero);
      canvas.restore();
      while (pair < boxes.length && boxes[pair].toRect().center.dy < bottom) {
        final rect = boxes[pair].toRect();
        final unit = pairs[pair++];
        if (rect.isEmpty) continue;
        unit.base.paint(
          canvas,
          Offset(rect.center.dx - unit.base.width / 2, rect.top + dy),
        );
        unit.reading.paint(
          canvas,
          Offset(
            rect.center.dx - unit.reading.width / 2,
            bottom + dy + (band - unit.reading.height) / 2,
          ),
        );
      }
      top = bottom;
    }
    canvas.restore();
  }

  void dispose() {
    paragraph.dispose();
    for (final pair in pairs) {
      pair.base.dispose();
      pair.reading.dispose();
    }
  }
}

class _ReadingPainter extends CustomPainter {
  const _ReadingPainter(this.layout);
  final ReadingLayout layout;
  @override
  void paint(Canvas canvas, Size size) => layout.paint(canvas, size);
  @override
  bool shouldRepaint(_ReadingPainter oldDelegate) =>
      oldDelegate.layout != layout;
}
