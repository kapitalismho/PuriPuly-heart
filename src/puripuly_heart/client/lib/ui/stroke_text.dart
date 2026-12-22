import 'package:flutter/widgets.dart';

import 'fit_text.dart';
import 'fonts.dart';

const strokeHeight = 1.15;
const strokeShare = .44;
const underline = 8.0;

final _break = RegExp('(?<!→) (?!\\d)|(?<=[ぁ-ん])(?=[ァ-ヶ一-龯\\d])');

typedef FittedRows = ({List<String> rows, double size});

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

FittedRows fitRows(
  String text,
  TextStyle style, {
  required double width,
  required double size,
  int lines = 1,
}) {
  const probe = 100.0;
  final widths = <String, double>{};
  double ems(String row) =>
      widths[row] ??= textWidth(row, style, probe) / probe;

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

  List<String> wrap(double size) {
    if (text.contains('\n')) {
      return text.split('\n');
    }
    var limit = width / size;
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

  final most = lines > 1 || !text.contains('\n')
      ? lines
      : '\n'.allMatches(text).length + 1;
  while (true) {
    final rows = wrap(size);
    final fits =
        rows.length <= most && rows.every((row) => ems(row) * size <= width);
    if (fits || size <= smallestText) {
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
}) => texts.fold(
  size,
  (size, text) =>
      fitRows(text, style, width: width, size: size, lines: lines).size,
);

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

final class Stroke {
  const Stroke({
    required this.color,
    required this.height,
    this.outset = 14,
    this.bottom = 5,
  });

  Stroke.under(double size, {required this.color, bool line = false})
    : height = line ? underline : size * strokeHeight * strokeShare,
      outset = size * .12,
      bottom = line ? 0 : size * .045;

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

  static Stroke lerp(Stroke a, Stroke b, double t) => Stroke(
    color: Color.lerp(a.color, b.color, t)!,
    height: a.height + (b.height - a.height) * t,
    outset: a.outset + (b.outset - a.outset) * t,
    bottom: a.bottom + (b.bottom - a.bottom) * t,
  );
}

class StrokeText extends StatefulWidget {
  const StrokeText(
    this.text, {
    super.key,
    required this.size,
    required this.color,
    this.stroke,
    this.language,
    this.delay = Duration.zero,
    this.animate = true,
  });

  final String text;
  final double size;
  final Color color;
  final Stroke? stroke;
  final String? language;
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
      style: languageStyle(DefaultTextStyle.of(context).style, widget.language)
          .copyWith(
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
