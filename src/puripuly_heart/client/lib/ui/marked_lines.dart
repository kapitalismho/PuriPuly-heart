import 'package:flutter/rendering.dart';
import 'package:flutter/widgets.dart';

import 'tokens.dart';

class MarkedLines extends SingleChildRenderObjectWidget {
  const MarkedLines({
    super.key,
    required this.fill,
    required this.size,
    required super.child,
  });

  final Animation<double> fill;
  final double size;

  @override
  RenderObject createRenderObject(BuildContext context) =>
      _RenderMarkedLines(fill, size, Tones.of(context).stroke);

  @override
  void updateRenderObject(BuildContext context, RenderObject renderObject) =>
      (renderObject as _RenderMarkedLines)
        ..fill = fill
        ..fontSize = size
        ..color = Tones.of(context).stroke;
}

class _RenderMarkedLines extends RenderProxyBox {
  _RenderMarkedLines(this._fill, this._fontSize, this._color);

  static const _stagger = .2;
  static const _inset = 12.0;

  Animation<double> _fill;
  set fill(Animation<double> value) {
    if (value == _fill) {
      return;
    }
    if (attached) {
      _fill.removeListener(markNeedsPaint);
      value.addListener(markNeedsPaint);
    }
    _fill = value;
    markNeedsPaint();
  }

  double _fontSize;
  set fontSize(double value) {
    if (value != _fontSize) {
      _fontSize = value;
      markNeedsPaint();
    }
  }

  Color _color;
  set color(Color value) {
    if (value != _color) {
      _color = value;
      markNeedsPaint();
    }
  }

  @override
  void attach(PipelineOwner owner) {
    super.attach(owner);
    _fill.addListener(markNeedsPaint);
  }

  @override
  void detach() {
    _fill.removeListener(markNeedsPaint);
    super.detach();
  }

  static RenderParagraph? _paragraph(RenderObject? from) {
    if (from is RenderParagraph?) {
      return from;
    }
    RenderParagraph? found;
    from.visitChildren((child) => found ??= _paragraph(child));
    return found;
  }

  static final _word = RegExp(r'\S+');
  List<Rect>? _lines;

  @override
  void performLayout() {
    super.performLayout();
    _lines = null;
  }

  List<Rect> _measure() {
    final paragraph = _paragraph(child);
    if (paragraph == null) {
      return const [];
    }
    final lines = <Rect>[];
    final text = paragraph.text.toPlainText(includeSemanticsLabels: false);
    for (final word in _word.allMatches(text)) {
      for (final box in paragraph.getBoxesForSelection(
        TextSelection(baseOffset: word.start, extentOffset: word.end),
      )) {
        final rect = box.toRect();
        if (lines.isNotEmpty && rect.top < lines.last.center.dy) {
          lines.last = lines.last.expandToInclude(rect);
        } else {
          lines.add(rect);
        }
      }
    }
    return lines;
  }

  @override
  void paint(PaintingContext context, Offset offset) {
    if (_fill.value > 0) {
      final lines = _lines ??= _measure();
      final length = 1 / (1 + (lines.length - 1) * _stagger);
      final paint = Paint()..color = _color;
      for (final (index, line) in lines.indexed) {
        final drawn = (_fill.value / length - index * _stagger).clamp(0.0, 1.0);
        if (drawn > 0) {
          context.canvas.drawRRect(
            RRect.fromRectAndRadius(
              Rect.fromLTWH(
                line.left - _inset,
                line.center.dy + _fontSize * .023,
                (line.width + _inset * 2) * drawn,
                _fontSize * .506,
              ).shift(offset),
              const Radius.circular(10),
            ),
            paint,
          );
        }
      }
    }
    super.paint(context, offset);
  }
}
