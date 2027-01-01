import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../ui/kit.dart';
import '../ui/slab.dart';
import '../ui/stroke_text.dart';
import '../ui/tokens.dart';

const _gap = 16.0;
const _tracks = 12;
const _textLeft = 30.0;

final class BentoCell {
  const BentoCell(this.column, this.columns, this.row, this.rows);

  final int column;
  final int columns;
  final int row;
  final int rows;

  static double _track(double length) =>
      (length - _gap * (_tracks + 1)) / _tracks;

  static double _start(double length, int at) =>
      _gap + (at - 1) * (_track(length) + _gap);

  static double _span(double length, int count) =>
      _track(length) * count + _gap * (count - 1);

  Rect get rect => Rect.fromLTWH(
    _start(designWidth, column),
    _start(designHeight, row),
    _span(designWidth, columns),
    _span(designHeight, rows),
  );

  Rect get key {
    final rect = this.rect;
    return Rect.fromLTWH(
      rect.left,
      rect.top,
      rect.width,
      rect.height - Depth.tile,
    );
  }
}

final class BentoTile {
  const BentoTile(
    this.cell, {
    this.text = '',
    this.art = const [],
    this.primary = false,
    this.size = 44,
    this.lines = 2,
  });

  final BentoCell cell;
  final String text;
  final List<Widget> art;
  final bool primary;
  final double size;
  final int lines;
}

class Bento extends StatefulWidget {
  const Bento({
    super.key,
    required this.tiles,
    required this.start,
    required this.later,
    required this.onStart,
    required this.onLater,
  });

  final List<BentoTile> tiles;
  final BentoCell start;
  final BentoCell later;
  final VoidCallback onStart;
  final VoidCallback onLater;

  @override
  State<Bento> createState() => _BentoState();
}

class _BentoState extends State<Bento> with SingleTickerProviderStateMixin {
  static const _delay = 100;
  static const _stagger = 160;
  static const _length = 320;

  late final int _span =
      _delay + (widget.tiles.length + 1) * _stagger + _length;
  late final _enter = AnimationController(
    vsync: this,
    duration: Duration(milliseconds: _span),
  )..forward();

  @override
  void dispose() {
    _enter.dispose();
    super.dispose();
  }

  Widget _placed(int index, Rect rect, Widget child) {
    final start = _delay + index * _stagger;
    final motion = _enter.drive(
      CurveTween(
        curve: Interval(
          start / _span,
          (start + _length) / _span,
          curve: Curve$.back,
        ),
      ),
    );
    return Positioned.fromRect(
      rect: rect,
      child: AnimatedBuilder(
        animation: motion,
        child: RepaintBoundary(child: child),
        builder: (context, child) => Opacity(
          opacity: motion.value.clamp(0, 1),
          child: Transform.translate(
            offset: Offset(0, 26 * (1 - motion.value)),
            child: child,
          ),
        ),
      ),
    );
  }

  Widget _button(
    String label,
    BentoCell cell,
    double size,
    KeyTone tone,
    TextStyle style,
    VoidCallback onTap,
  ) => Slab(
    kind: keyKind(context, depth: Depth.tile, tone: tone, radius: panelRadius),
    label: label,
    onTap: onTap,
    child: Center(
      child: Builder(
        builder: (context) => Text(
          label,
          softWrap: false,
          style: style.copyWith(
            fontSize: lineSize(
              label,
              style,
              width: cell.rect.width - 2 * _textLeft,
              size: size,
            ),
            color: Ink.of(context),
          ),
        ),
      ),
    ),
  );

  Widget _tile(BentoTile tile) {
    final tones = Tones.of(context);
    final style = flatStyle(context);
    final fitted = fitRows(
      tile.text,
      style,
      width: tile.cell.rect.width - 2 * _textLeft,
      size: tile.size,
      lines: tile.lines,
    );
    return ClipRRect(
      borderRadius: BorderRadius.circular(panelRadius),
      child: ColoredBox(
        color: tile.primary ? tones.primary : tones.surface,
        child: Stack(
          fit: StackFit.expand,
          children: [
            ...tile.art,
            if (tile.text.isNotEmpty)
              Positioned(
                left: _textLeft,
                top: 26,
                child: Text(
                  fitted.rows.join('\n'),
                  softWrap: false,
                  style: style.copyWith(
                    fontSize: fitted.size,
                    height: 1.2,
                    color: tile.primary ? tones.onPrimary : tones.on,
                  ),
                ),
              ),
          ],
        ),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    final text = context.app.text;
    final count = widget.tiles.length;
    final style = flatStyle(context);
    return ColoredBox(
      color: tones.bg,
      child: Stack(
        fit: StackFit.expand,
        children: [
          for (final (index, tile) in widget.tiles.indexed)
            _placed(index, tile.cell.rect, _tile(tile)),
          _placed(
            count,
            widget.later.key,
            _button(
              text('notice.later'),
              widget.later,
              34,
              KeyTone.tonal,
              style,
              widget.onLater,
            ),
          ),
          _placed(
            count + 1,
            widget.start.key,
            _button(
              text('notice.start'),
              widget.start,
              60,
              KeyTone.hot,
              style,
              () {
                if (_enter.isCompleted) {
                  widget.onStart();
                }
              },
            ),
          ),
        ],
      ),
    );
  }
}
