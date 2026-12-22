import 'dart:math' as math;

import 'package:flutter/widgets.dart';

import 'fit_text.dart';
import 'fonts.dart';

const strokeHeight = 1.15;
const strokeShare = .44;
const underline = 8.0;

final _break = RegExp('(?<!→) (?!\\d)|(?<=[ぁ-ん])(?=[ァ-ヶ一-龯\\d])');
final _kana = RegExp('[\u3040-\u30ff]');
final _hangul = RegExp('[\uac00-\ud7a3]');
final _han = RegExp('[\u4e00-\u9fff]');

TextStyle flatStyle(BuildContext context, {String said = ''}) {
  final style = DefaultTextStyle.of(context).style;
  final language = _kana.hasMatch(said)
      ? 'ja'
      : _hangul.hasMatch(said)
      ? 'ko'
      : _han.hasMatch(said)
      ? 'zh-CN'
      : null;
  return languageStyle(style, language).copyWith(
    height: 1.43,
    letterSpacing: switch (style.locale?.languageCode) {
      'ja' => .5,
      'zh' => .4,
      _ => .25,
    },
  );
}

typedef FittedRows = ({List<String> rows, double size});

class FlatType extends StatelessWidget {
  const FlatType({super.key, required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) =>
      DefaultTextStyle(style: flatStyle(context), child: child);
}

double ems(String text) {
  var width = 0.0;
  for (final rune in text.runes) {
    width += rune >= 0x1100
        ? 1
        : rune == 0x20
        ? .35
        : _capital(String.fromCharCode(rune))
        ? .95
        : .62;
  }
  return width;
}

bool _capital(String char) => char != char.toLowerCase();

double textWidth(String text, TextStyle style, double size) {
  final painter = TextPainter(
    text: TextSpan(
      text: text,
      style: style.copyWith(fontSize: size),
    ),
    textDirection: TextDirection.ltr,
  )..layout();
  final width = painter.width;
  painter.dispose();
  return width;
}

List<String> wrapRows(String text, double limit) {
  if (text.contains('\n')) {
    return text.split('\n');
  }
  final cuts = [
    0,
    for (final cut in _break.allMatches(text)) cut.start,
    text.length,
  ];
  final pieces = [
    for (var index = 0; index + 1 < cuts.length; index++)
      text.substring(cuts[index], cuts[index + 1]),
  ];

  List<String> fill(double limit) {
    final rows = [''];
    for (final piece in pieces) {
      if (rows.last.isNotEmpty && ems((rows.last + piece).trim()) > limit) {
        rows.add(piece);
      } else {
        rows.last += piece;
      }
    }
    return [for (final row in rows) row.trim()];
  }

  var rows = fill(limit);
  while (rows.length > 1 && limit > .25) {
    limit -= .25;
    final tighter = fill(limit);
    if (tighter.length > rows.length) {
      break;
    }
    rows = tighter;
  }
  return rows;
}

FittedRows fitRows(
  String text,
  TextStyle style, {
  required double width,
  required double size,
  int lines = 1,
  double? room,
}) {
  final most = math.max(lines, '\n'.allMatches(text).length + 1);
  final free = (room ?? width) + 1;
  while (true) {
    final rows = wrapRows(text, width / size);
    if (size <= smallestText ||
        rows.length <= most &&
            rows.every((row) => ems(row) * size <= width) &&
            rows.every((row) => textWidth(row, style, size) <= free)) {
      return (rows: rows, size: size);
    }
    size -= 1;
  }
}

double evenSize(
  Iterable<String> texts,
  TextStyle style, {
  required double width,
  required double size,
  int lines = 1,
  double? room,
}) => texts.fold(
  size,
  (size, text) => fitRows(
    text,
    style,
    width: width,
    size: size,
    lines: lines,
    room: room,
  ).size,
);

double lineSize(
  String text,
  TextStyle style, {
  required double width,
  required double size,
  double margin = 0,
  double? room,
}) {
  final free = (room ?? width) + 1;
  var fitted = math.min(size, (width / (ems(text) + margin)).floorToDouble());
  while (fitted > smallestText &&
      textWidth(text, style, fitted) + margin * fitted > free) {
    fitted -= 1;
  }
  return fitted;
}

void paintStroke(Canvas canvas, Rect track, Color color, double drawn) {
  if (drawn <= 0) {
    return;
  }
  final shape = RRect.fromRectAndRadius(track, const Radius.circular(10));
  final paint = Paint()..color = color;
  if (drawn >= 1) {
    canvas.drawRRect(shape, paint);
    return;
  }
  canvas
    ..save()
    ..clipRRect(shape)
    ..drawRRect(shape.shift(Offset(track.width * (drawn - 1), 0)), paint)
    ..restore();
}

double strokeUnder(double size) =>
    (size * strokeHeight * strokeShare).roundToDouble();

double strokeInset(double size) => (size * .12).roundToDouble();

final class Stroke {
  const Stroke({
    required this.color,
    required this.height,
    this.outset = 14,
    this.bottom = 5,
  });

  Stroke.under(double size, {required this.color, bool line = false})
    : height = line ? underline : strokeUnder(size),
      outset = strokeInset(size),
      bottom = line ? 0 : (size * .045).roundToDouble();

  final Color color;
  final double height;
  final double outset;
  final double bottom;

  Rect track(Size size) => Rect.fromLTRB(
    -outset,
    size.height - bottom - height,
    size.width + outset,
    size.height - bottom,
  );
}

class StrokeText extends StatefulWidget {
  const StrokeText(
    this.text, {
    super.key,
    required this.size,
    required this.color,
    this.stroke,
    this.delay = Duration.zero,
    this.animate = true,
  });

  final String text;
  final double size;
  final Color color;
  final Stroke? stroke;
  final Duration delay;
  final bool animate;

  @override
  State<StrokeText> createState() => _StrokeTextState();
}

class _StrokeTextState extends State<StrokeText>
    with SingleTickerProviderStateMixin {
  static const _length = 420;

  late final _draw = AnimationController(
    vsync: this,
    duration: Duration(milliseconds: widget.delay.inMilliseconds + _length),
    value: widget.animate ? 0 : 1,
  )..forward();

  @override
  void dispose() {
    _draw.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final stroke = widget.stroke;
    final label = Text(
      widget.text,
      softWrap: false,
      style: flatStyle(context).copyWith(
        fontSize: widget.size,
        height: strokeHeight,
        color: widget.color,
      ),
    );
    if (stroke == null) {
      return label;
    }
    return CustomPaint(
      painter: _StrokePainter(
        _draw,
        widget.delay.inMilliseconds / _draw.duration!.inMilliseconds,
        stroke,
      ),
      child: label,
    );
  }
}

class _StrokePainter extends CustomPainter {
  _StrokePainter(this.draw, this.start, this.stroke) : super(repaint: draw);

  final Animation<double> draw;
  final double start;
  final Stroke stroke;

  @override
  void paint(Canvas canvas, Size size) => paintStroke(
    canvas,
    stroke.track(size),
    stroke.color,
    Curves.easeOutCubic.transform(
      ((draw.value - start) / (1 - start)).clamp(0, 1),
    ),
  );

  @override
  bool shouldRepaint(_StrokePainter old) =>
      old.stroke.color != stroke.color || old.stroke.height != stroke.height;
}
