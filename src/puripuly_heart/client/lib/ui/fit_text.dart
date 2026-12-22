import 'dart:math' as math;

import 'package:flutter/rendering.dart';
import 'package:flutter/widgets.dart';

import 'fonts.dart';
import 'slab.dart';

const smallestText = 13.0;

double fittedSize(
  InlineSpan Function(double size) span, {
  required double from,
  required double maxWidth,
  double maxHeight = double.infinity,
  int? lines,
  double smallest = smallestText,
  TextAlign align = TextAlign.start,
}) {
  final painter = TextPainter(
    textDirection: TextDirection.ltr,
    textAlign: align,
  );
  var size = from;
  while (true) {
    painter
      ..text = span(size)
      ..layout(maxWidth: lines == 1 ? double.infinity : maxWidth);
    final wide = lines == 1 ? painter.width : painter.minIntrinsicWidth;
    final fits =
        wide <= maxWidth + 1 &&
        painter.height <= maxHeight + 1 &&
        (lines == null ||
            lines == 1 ||
            painter.computeLineMetrics().length <= lines);
    if (fits || size <= smallest) {
      painter.dispose();
      return size;
    }
    final step = size > 60 ? 2.0 : 1.0;
    final guess = wide > maxWidth
        ? (size * maxWidth / wide).ceilToDouble()
        : size;
    size = math.max(smallest, math.min(size - step, guess));
  }
}

class FitText extends StatelessWidget {
  const FitText(
    this.text, {
    super.key,
    required this.size,
    this.lines = 1,
    this.align = TextAlign.start,
    this.height,
    this.color,
    this.opacity = 1,
    this.style,
    this.keep = true,
  }) : span = null;

  const FitText.rich(
    this.span, {
    super.key,
    required this.size,
    this.lines = 1,
    this.align = TextAlign.start,
    this.height,
    this.color,
    this.opacity = 1,
    this.style,
  }) : text = '',
       keep = true;

  final String text;
  final InlineSpan Function(double size)? span;
  final double size;
  final int? lines;
  final TextAlign align;
  final double? height;
  final Color? color;
  final double opacity;
  final TextStyle? style;
  final bool keep;

  @override
  Widget build(BuildContext context) {
    var ink = color ?? Ink.of(context);
    if (opacity != 1) {
      ink = ink.withValues(alpha: ink.a * opacity);
    }
    final base = (style ?? DefaultTextStyle.of(context).style).copyWith(
      color: ink,
      height: height,
    );
    return _FitText(
      text: keep ? keepWords(text) : text,
      span: span,
      base: base,
      size: size,
      lines: lines,
      align: align,
      label: text,
    );
  }
}

class _FitText extends LeafRenderObjectWidget {
  const _FitText({
    required this.text,
    required this.span,
    required this.base,
    required this.size,
    required this.lines,
    required this.align,
    required this.label,
  });

  final String text;
  final InlineSpan Function(double size)? span;
  final TextStyle base;
  final double size;
  final int? lines;
  final TextAlign align;
  final String label;

  InlineSpan at(double size) => TextSpan(
    text: span == null ? text : null,
    style: base.copyWith(fontSize: size),
    children: span == null ? null : [span!(size)],
  );

  @override
  RenderObject createRenderObject(BuildContext context) => _RenderFitText(this);

  @override
  void updateRenderObject(BuildContext context, _RenderFitText renderObject) =>
      renderObject.widget = this;
}

class _RenderFitText extends RenderBox with RelayoutWhenSystemFontsChangeMixin {
  _RenderFitText(this._widget);

  _FitText _widget;
  BoxConstraints? _fittedFor;
  double _fitted = 0;
  final _painter = TextPainter(
    textDirection: TextDirection.ltr,
    textWidthBasis: TextWidthBasis.longestLine,
  );

  set widget(_FitText value) {
    final old = _widget;
    _widget = value;
    final comparison = old.at(value.size).compareTo(value.at(value.size));
    if (old.size != value.size ||
        old.lines != value.lines ||
        old.align != value.align ||
        comparison == RenderComparison.layout) {
      _fittedFor = null;
      markNeedsLayout();
      markNeedsSemanticsUpdate();
    } else if (comparison != RenderComparison.identical) {
      _painter
        ..text = value.at(_fitted)
        ..layout(minWidth: _minWidth, maxWidth: _maxWidth);
      markNeedsPaint();
    }
  }

  @override
  void systemFontsDidChange() {
    super.systemFontsDidChange();
    _painter.markNeedsLayout();
    _fittedFor = null;
  }

  double _minWidth = 0;
  double _maxWidth = double.infinity;

  double _fit(BoxConstraints constraints) => fittedSize(
    _widget.at,
    from: _widget.size,
    maxWidth: constraints.maxWidth,
    maxHeight: constraints.maxHeight,
    lines: _widget.lines,
    align: _widget.align,
  );

  void _arrange(BoxConstraints constraints, double size) {
    _maxWidth = _widget.lines == 1 ? double.infinity : constraints.maxWidth;
    _minWidth = 0;
    _painter
      ..text = _widget.at(size)
      ..textAlign = _widget.align
      ..layout(minWidth: _minWidth, maxWidth: _maxWidth);
  }

  @override
  void performLayout() {
    if (_fittedFor != constraints) {
      _fitted = _fit(constraints);
      _fittedFor = constraints;
    }
    _arrange(constraints, _fitted);
    size = constraints.constrain(Size(_painter.width, _painter.height));
  }

  @override
  Size computeDryLayout(BoxConstraints constraints) {
    final painter =
        TextPainter(
          textDirection: TextDirection.ltr,
          textAlign: _widget.align,
          textWidthBasis: TextWidthBasis.longestLine,
          text: _widget.at(_fit(constraints)),
        )..layout(
          maxWidth: _widget.lines == 1 ? double.infinity : constraints.maxWidth,
        );
    final result = constraints.constrain(Size(painter.width, painter.height));
    painter.dispose();
    return result;
  }

  @override
  double computeMinIntrinsicWidth(double height) =>
      computeMaxIntrinsicWidth(height);

  @override
  double computeMaxIntrinsicWidth(double height) =>
      computeDryLayout(const BoxConstraints()).width;

  @override
  double computeMinIntrinsicHeight(double width) =>
      computeDryLayout(BoxConstraints(maxWidth: width)).height;

  @override
  double computeMaxIntrinsicHeight(double width) =>
      computeMinIntrinsicHeight(width);

  @override
  double computeDistanceToActualBaseline(TextBaseline baseline) =>
      _painter.computeDistanceToActualBaseline(baseline);

  @override
  void paint(PaintingContext context, Offset offset) {
    final slack = size.width - _painter.width;
    final left = switch (_widget.align) {
      TextAlign.center => slack / 2,
      TextAlign.right || TextAlign.end => slack,
      _ => 0.0,
    };
    _painter.paint(context.canvas, offset.translate(left, 0));
  }

  @override
  void describeSemanticsConfiguration(SemanticsConfiguration config) {
    super.describeSemanticsConfiguration(config);
    config
      ..textDirection = TextDirection.ltr
      ..label = _widget.span == null
          ? _widget.label
          : _widget.at(_widget.size).toPlainText();
  }

  @override
  void dispose() {
    _painter.dispose();
    super.dispose();
  }
}
