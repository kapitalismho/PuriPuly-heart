import 'dart:convert';
import 'dart:io';

import 'paths.dart';
import 'protocol.dart';

const appLocales = ['en', 'ko', 'zh-CN', 'ja', 'ru'];

final class Catalog {
  Catalog._(this.locale, this._texts, this._fallback);

  factory Catalog(String? locale) {
    final resolved = resolveLocale(locale);
    return Catalog._(resolved, _bundle(resolved), _bundle('en'));
  }

  static final _bundles = <String, Map<String, Object?>>{};

  final String locale;
  final Map<String, Object?> _texts;
  final Map<String, Object?> _fallback;

  static String resolveLocale(String? locale) {
    if (locale == null || locale.isEmpty) {
      return 'en';
    }
    final name = locale.replaceAll('_', '-');
    if (appLocales.contains(name)) {
      return name;
    }
    final language = name.split('-').first.toLowerCase();
    return appLocales.firstWhere(
      (item) => item.split('-').first == language,
      orElse: () => 'en',
    );
  }

  static Map<String, Object?> _bundle(String locale) =>
      _bundles[locale] ??= jsonDecode(
        File('${sharedData.path}/i18n/$locale.json').readAsStringSync(),
      ) as Map<String, Object?>;

  bool has(String key) => _texts.containsKey(key) || _fallback.containsKey(key);

  String call(String key, [Map<String, Object?> values = const {}]) {
    final text = (_texts[key] ?? _fallback[key] ?? key) as String;
    if (values.isEmpty || !text.contains('{')) {
      return text;
    }
    return text.replaceAllMapped(
      _placeholder,
      (match) => values.containsKey(match[1])
          ? '${values[match[1]] ?? ''}'
          : match[0]!,
    );
  }

  static final _placeholder = RegExp(r'\{(\w+)\}');

  String message(Message message) => call(message.id, {
    for (final MapEntry(:key, :value) in message.values.entries)
      key: any(value),
  });

  String any(Object value) => value is Message ? message(value) : '$value';

  String option(Option option) => switch (option.label) {
    final label? => message(label),
    null => option.name ?? '${option.value}',
  };

  Iterable<String> get languages => _fallback.keys
      .where((key) => key.startsWith('language.'))
      .map((key) => key.substring(9));

  String language(String code) {
    final key = 'language.$code';
    return has(key) ? call(key) : code;
  }
}

(String, String) splitNote(String name) {
  final match = _note.firstMatch(name);
  return match == null ? (name, '') : (match[1]!, match[2]!);
}

final _note = RegExp(r'^(.*?)\s*[(（](.*)[)）]$', dotAll: true);
