import 'dart:math' as math;
import 'dart:ui';

import '../core/catalog.dart';
import '../screens/deck.dart';
import 'lettering.dart';

final class Word {
  const Word(this.text, this.at, this.size);

  final String text;
  final Offset at;
  final double size;
}

final class Question {
  Question(this.text, {required String own, required this.codes})
    : own = _word(text, shortLanguage(text, own), 488, rightAligned: true) {
    final width = emWidth(this.own.text, text.locale) * this.own.size;
    final mark = emWidth('?', text.locale) * _largest;
    unknown = Word(
      '?',
      Offset(_other + math.max(0, width - mark) / 2, _top(_largest)),
      _largest,
    );
  }

  static const _largest = 118.0;
  static const _other = 648.0;
  static const swap = Rect.fromLTWH(524, 211, 88, 88);
  static const more = Rect.fromLTWH(449, 700, 238, 58);

  static double _top(double size) => 255 - size * .6;

  static Word _word(
    Catalog text,
    String name,
    double x, {
    bool rightAligned = false,
  }) {
    final size = fitRows([name], text.locale, 400, _largest);
    final width = emWidth(name, text.locale) * size;
    return Word(name, Offset(rightAligned ? x - width : x, _top(size)), size);
  }

  final Catalog text;
  final List<String> codes;
  final Word own;
  late final Word unknown;

  Word other(String code) => _word(text, shortLanguage(text, code), _other);

  Rect key(int index) => Rect.fromLTWH(64 + 257.0 * index, 476, 237, 124);

  double keySize(int index) =>
      fitRows([shortLanguage(text, codes[index])], text.locale, 195, 40);
}

const _suggested = ['ja', 'en', 'zh-CN', 'ko', 'ru'];

List<String> suggestions(String own, [String? first]) => [
  ?first,
  ..._suggested
      .where((code) => code != own && code != first)
      .take(first == null ? 4 : 3),
];
