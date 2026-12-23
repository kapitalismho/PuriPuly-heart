import 'dart:math' as math;

import 'package:flutter/widgets.dart';

import '../ui/fonts.dart';
import 'timeline.dart';

final class Glyphs {
  Glyphs(
    String text, {
    required String language,
    required double size,
    double? height,
  }) : this._(
         text,
         uiTextStyle(language, _blank).copyWith(fontSize: size, height: height),
         strut: height != null,
       );

  Glyphs.icon(IconData icon, double size)
    : this._(
        String.fromCharCode(icon.codePoint),
        TextStyle(
          inherit: false,
          fontFamily: icon.fontFamily,
          fontSize: size,
          height: 1,
          textBaseline: TextBaseline.alphabetic,
          leadingDistribution: TextLeadingDistribution.even,
        ),
        strut: false,
      );

  Glyphs.styled(String text, TextStyle style)
    : this._(text, style, strut: false);

  Glyphs._(this._text, this._style, {required bool strut})
    : _painter = TextPainter(
        text: TextSpan(text: _text, style: _style),
        textDirection: TextDirection.ltr,
        maxLines: 1,
        strutStyle: strut
            ? StrutStyle.fromTextStyle(_style, forceStrutHeight: true)
            : null,
      )..layout();

  static const _blank = Color(0xff000000);

  final String _text;
  final TextStyle _style;
  final TextPainter _painter;
  Color? _ink;

  double get width => _painter.width;
  double get height => _painter.height;

  void paint(Canvas canvas, Offset at, Color ink) {
    if (_ink != ink) {
      _ink = ink;
      _painter
        ..text = TextSpan(
          text: _text,
          style: _style.copyWith(color: ink),
        )
        ..layout();
    }
    _painter.paint(canvas, at.translate(-(_style.letterSpacing ?? 0) / 2, 0));
  }

  void centre(Canvas canvas, Size size, Color ink) => paint(
    canvas,
    Offset((size.width - width) / 2, (size.height - height) / 2),
    ink,
  );
}

final _ems = <(String, String), double>{};

double emWidth(String text, String language) => _ems[(text, language)] ??=
    Glyphs(text, language: language, size: 100).width / 100;

double fitRows(
  Iterable<String> rows,
  String language,
  double width,
  double largest,
) => math.min(
  largest,
  (width / rows.map((row) => emWidth(row, language)).reduce(math.max))
      .floorToDouble(),
);

enum Side { left, centre }

final class Letters {
  Letters(
    this.rows, {
    required String language,
    required this.size,
    required double x,
    required double y,
    Side side = Side.centre,
    Color? ink,
    Color? mark,
  }) {
    final width =
        rows.map((row) => emWidth(row, language)).reduce(math.max) * size;
    final line = size * 1.2;
    final height = rows.length * line;
    node = Node(
      Rect.fromLTWH(
        side == Side.left ? x : x - width / 2,
        y - height / 2,
        width,
        height,
      ),
      ink: ink,
    );
    for (final (index, row) in rows.indexed) {
      final glyphs = [
        for (final letter in row.characters)
          Glyphs(letter, language: language, size: size, height: 1.2),
      ];
      final total = glyphs.fold(0.0, (sum, glyph) => sum + glyph.width);
      final top = index * line;
      var left = side == Side.left ? 0.0 : (width - total) / 2;
      if (mark != null) {
        marks.add(
          node.add(
            Node(
              Rect.fromLTWH(
                left - size * .1,
                top + line * .52,
                total + size * .2,
                line * .44,
              ),
              radius: size * .12,
              fill: mark,
              origin: const Offset(0, .5),
            ),
          ),
        );
      }
      final letters = <Node>[];
      for (final (at, letter) in row.characters.indexed) {
        final glyph = glyphs[at];
        letters.add(
          node.add(
            Node(
              Rect.fromLTWH(left, top, glyph.width, line),
              draw: letter.trim().isEmpty
                  ? null
                  : (canvas, _, ink) => glyph.paint(canvas, Offset.zero, ink),
            ),
          ),
        );
        left += glyph.width;
      }
      lines.add(letters);
    }
  }

  final List<String> rows;
  final double size;
  late final Node node;
  final lines = <List<Node>>[];
  final marks = <Node>[];

  Iterable<Node> get all => lines.expand((line) => line);

  Offset centreOf(Node letter) => node.box.topLeft + letter.box.center;

  Node? under(String word, Color color) {
    final text = rows.first;
    final index = text.indexOf(word);
    if (index < 0) {
      return null;
    }
    final first = text.substring(0, index).characters.length;
    final last = first + word.characters.length - 1;
    final start = lines.first[first].box;
    final stop = lines.first[last].box;
    final mark = Node(
      Rect.fromLTRB(
        start.left - size * .08,
        start.top + start.height * .52,
        stop.right + size * .08,
        start.top + start.height * .96,
      ),
      radius: size * .12,
      fill: color,
      origin: const Offset(0, .5),
    );
    node.children.insert(0, mark);
    return mark;
  }
}
