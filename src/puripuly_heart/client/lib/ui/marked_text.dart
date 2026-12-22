import 'dart:math' as math;

import 'package:flutter/widgets.dart';

import '../app/model.dart';
import 'entry_menu.dart';
import 'fit_text.dart';
import 'fonts.dart';
import 'kit.dart';
import 'slab.dart';
import 'tokens.dart';

class MarkedText extends StatefulWidget {
  const MarkedText(
    this.text, {
    super.key,
    required this.size,
    required this.height,
    this.language,
    this.marked = true,
    this.color,
    this.cap,
    this.onSized,
  });

  final String text;
  final double size;
  final double height;
  final String? language;
  final bool marked;
  final Color? color;
  final double? cap;
  final ValueChanged<double>? onSized;

  @override
  State<MarkedText> createState() => _MarkedTextState();
}

class _MarkedTextState extends State<MarkedText>
    with SingleTickerProviderStateMixin {
  late final _fill = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 570),
  );

  @override
  void initState() {
    super.initState();
    if (widget.marked) {
      _fill.forward();
    }
  }

  @override
  void didUpdateWidget(MarkedText old) {
    super.didUpdateWidget(old);
    if (widget.marked && !old.marked) {
      _fill.forward(from: 0);
    } else if (!widget.marked) {
      _fill.value = 0;
    }
  }

  @override
  void dispose() {
    _fill.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final style = languageStyle(
      DefaultTextStyle.of(context).style,
      widget.language,
    ).copyWith(color: widget.color ?? Ink.of(context), height: widget.height);
    final text = keepWords(widget.text);
    return LayoutBuilder(
      builder: (context, box) {
        final size = fittedSize(
          (size) => TextSpan(
            text: text,
            style: style.copyWith(fontSize: size),
          ),
          from: widget.cap ?? widget.size,
          maxWidth: box.maxWidth,
          maxHeight: box.maxHeight,
        );
        widget.onSized?.call(size);
        final span = TextSpan(
          text: text,
          style: style.copyWith(fontSize: size),
        );
        final lines = size > smallestText || !box.hasBoundedHeight
            ? null
            : math.max(1, (box.maxHeight / (size * widget.height)).floor());
        return CustomPaint(
          painter: widget.marked
              ? _LinesPainter(_fill, span, Tones.of(context).stroke, lines)
              : null,
          child: Text.rich(
            span,
            maxLines: lines,
            overflow: lines == null ? null : TextOverflow.ellipsis,
            textWidthBasis: TextWidthBasis.parent,
            semanticsLabel: widget.text,
          ),
        );
      },
    );
  }
}

class _LinesPainter extends CustomPainter {
  _LinesPainter(this.fill, this.span, this.color, this.most)
    : super(repaint: fill);

  final Animation<double> fill;
  final TextSpan span;
  final Color color;
  final int? most;
  List<LineMetrics>? _lines;
  double _width = 0;

  List<LineMetrics> _measure(double width) {
    final painter = TextPainter(
      text: span,
      textDirection: TextDirection.ltr,
      maxLines: most,
      ellipsis: most == null ? null : '\u2026',
    )..layout(maxWidth: width);
    final lines = painter.computeLineMetrics();
    painter.dispose();
    _width = width;
    return lines;
  }

  @override
  void paint(Canvas canvas, Size size) {
    final lines = _width == size.width
        ? _lines!
        : _lines = _measure(size.width);
    final total = lines.fold(0.0, (sum, line) => sum + line.width + 24);
    final shown = Curve$.cubic.transform(
      ((fill.value * 570 - 150) / 420).clamp(0, 1),
    );
    var left = total * shown;
    final paint = Paint()..color = color;
    final glyphs = span.style!.fontSize! * 1.15;
    for (final line in lines) {
      if (left <= 0) {
        return;
      }
      final full = line.width + 24;
      final width = full < left ? full : left;
      left -= full;
      final middle = line.baseline - line.ascent + line.height / 2;
      final top = middle - glyphs / 2;
      canvas.drawRRect(
        RRect.fromRectAndRadius(
          Rect.fromLTWH(-12, top + glyphs * .52, width, glyphs * .44),
          const Radius.circular(10),
        ),
        paint,
      );
    }
  }

  @override
  bool shouldRepaint(_LinesPainter old) =>
      old.color != color || old.span != span || old.most != most;
}

class PickableText extends StatefulWidget {
  const PickableText({super.key, required this.child, required this.onPicked});

  final Widget child;
  final void Function(String? text, VoidCallback clear) onPicked;

  @override
  State<PickableText> createState() => _PickableTextState();
}

class _PickableTextState extends State<PickableText> {
  final _region = GlobalKey<SelectableRegionState>();
  final _focus = FocusNode(canRequestFocus: false, skipTraversal: true);

  @override
  void dispose() {
    _focus.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => TapRegion(
    groupId: _region,
    onTapOutside: (_) => _region.currentState?.clearSelection(),
    child: DefaultSelectionStyle(
      selectionColor: Tones.of(context).stroke,
      cursorColor: Tones.of(context).primary,
      child: SelectableRegion(
        key: _region,
        focusNode: _focus,
        selectionControls: desktopEntryControls,
        contextMenuBuilder: (menu, region) => EntryMenu(
          from: context,
          anchor: region.contextMenuAnchors.primaryAnchor,
          onClose: region.hideToolbar,
          group: _region,
          items: [
            if (context.app.hasPick) (MenuWord.copy, context.app.copyPick),
            (
              MenuWord.selectAll,
              () => region.selectAll(SelectionChangedCause.toolbar),
            ),
          ],
        ),
        onSelectionChanged: (content) => widget.onPicked(
          content?.plainText.replaceAll('\u2060', ''),
          () => _region.currentState?.clearSelection(),
        ),
        child: widget.child,
      ),
    ),
  );
}
