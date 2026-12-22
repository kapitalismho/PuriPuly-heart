import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import '../core/paths.dart';

const nanum = 'Nanum';
const mplus = 'Mplus';
const hanCn = 'HanCN';
const captionLatin = 'CapL';
const captionCjk = 'Cap';
const materialIcons = 'MaterialIcons';

const _files = {
  nanum: 'NanumSquareRoundEB.ttf',
  mplus: 'MPLUSRounded1c-Bold.ttf',
  hanCn: 'ResourceHanRoundedCN-Bold.ttf',
  captionLatin: 'NotoSans-Medium.ttf',
  captionCjk: 'NotoSansCJK-Medium.ttc',
};

final _loading = <String, Future<void>>{};

Future<void> loadFont(String family) => _loading[family] ??= _load(family);

Future<void> _load(String family) async {
  final file = File('${sharedData.path}/fonts/${_files[family]}');
  final bytes = await file.readAsBytes();
  await loadFontFromList(bytes, fontFamily: family);
}

Future<void> loadFontFromList(Uint8List bytes, {required String fontFamily}) =>
    (FontLoader(
      fontFamily,
    )..addFont(Future.value(ByteData.sublistView(bytes)))).load();

Future<void> loadUiFont(String locale) {
  final first = uiFamilies(locale).firstWhere(_files.containsKey);
  return loadFont(first);
}

Future<void> loadUiFonts() async {
  for (final family in const [nanum, mplus, hanCn]) {
    await loadFont(family);
  }
}

Future<void> loadCaptionFonts() =>
    Future.wait([loadFont(captionLatin), loadFont(captionCjk)]);

List<String> uiFamilies(String locale) => switch (locale) {
  'ja' => const [mplus, nanum, hanCn],
  'zh-CN' => const [hanCn, mplus, nanum],
  'ru' => const ['Segoe UI', mplus, hanCn, nanum],
  _ => const [nanum, mplus, hanCn],
};

TextStyle uiTextStyle(String locale, Color color) {
  final families = uiFamilies(locale);
  return TextStyle(
    inherit: false,
    color: color,
    fontSize: 26,
    fontWeight: FontWeight.w700,
    fontFamily: families.first,
    fontFamilyFallback: [
      ...families.skip(1),
      'Malgun Gothic',
      'Segoe UI',
      'Leelawadee UI',
    ],
    leadingDistribution: TextLeadingDistribution.even,
    textBaseline: TextBaseline.alphabetic,
    decoration: TextDecoration.none,
    locale: switch (locale) {
      'zh-CN' => const Locale.fromSubtags(
        languageCode: 'zh',
        scriptCode: 'Hans',
        countryCode: 'CN',
      ),
      _ => Locale(locale),
    },
  );
}

TextStyle captionTextStyle(double size, {double height = 1.136}) => TextStyle(
  inherit: false,
  fontSize: size,
  height: height,
  fontWeight: FontWeight.w500,
  fontFamily: captionLatin,
  fontFamilyFallback: const [captionCjk],
  leadingDistribution: TextLeadingDistribution.even,
  textBaseline: TextBaseline.alphabetic,
  decoration: TextDecoration.none,
);

TextStyle desktopCaptionStyle(double size) => TextStyle(
  inherit: false,
  fontSize: size,
  fontFamily: captionCjk,
  letterSpacing: .25,
  leadingDistribution: TextLeadingDistribution.even,
  textBaseline: TextBaseline.alphabetic,
  decoration: TextDecoration.none,
);

TextStyle languageStyle(TextStyle base, String? language) {
  if (language == null || language.isEmpty) {
    return base;
  }
  final locale = switch (language) {
    'zh' || 'zh-CN' || 'zh-TW' || 'yue' => 'zh-CN',
    _ => language,
  };
  final own = uiTextStyle(locale, base.color!);
  return base.copyWith(
    fontFamily: own.fontFamily,
    fontFamilyFallback: own.fontFamilyFallback,
    locale: own.locale,
  );
}

String keepWords(String text) {
  if (!_hangul.hasMatch(text)) {
    return text;
  }
  final joined = StringBuffer();
  var open = false;
  for (final cluster in text.characters) {
    final joins = _joins(cluster.runes.first);
    if (open && joins) {
      joined.writeCharCode(0x2060);
    }
    joined.write(cluster);
    open = joins;
  }
  return joined.toString();
}

final _hangul = RegExp('[\uAC00-\uD7A3]');

bool _joins(int rune) =>
    rune > 0x20 && rune != 0xA0 && rune != 0x3000 && rune != 0x2060;
