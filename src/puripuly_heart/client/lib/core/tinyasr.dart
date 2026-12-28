import '../core/catalog.dart';
import '../core/protocol.dart';

const tinyAsrPriorityLanguages = ['zh-CN', 'zh-TW', 'en', 'ja', 'ko'];

const Map<String, List<String>> tinyAsrPackLanguages = {
  'tinyasr-zh': ['zh-CN', 'zh-TW'],
  'tinyasr-en-es-it-pt': ['en', 'es', 'it', 'pt'],
  'tinyasr-ja': ['ja'],
  'tinyasr-ko': ['ko'],
  'tinyasr-fr-de': ['fr', 'de'],
  'tinyasr-en-ru-uk': ['ru', 'uk'],
  'tinyasr-nl-sv-no-da-is-af': ['nl', 'sv', 'no', 'da'],
  'tinyasr-pl-cs-sk': ['pl', 'cs', 'sk'],
  'tinyasr-hu-fi-et': ['hu', 'fi', 'et'],
  'tinyasr-id-ms': ['id', 'ms'],
  'tinyasr-lt-lv': ['lt', 'lv'],
  'tinyasr-ar': ['ar'],
  'tinyasr-bg-sr-hr-bs-sl-mk': ['bg'],
  'tinyasr-el': ['el'],
  'tinyasr-hi-mr-ur': ['hi'],
  'tinyasr-ro-sq': ['ro'],
  'tinyasr-th-lo': ['th'],
  'tinyasr-tr-az': ['tr'],
  'tinyasr-vi': ['vi'],
};

bool isTinyAsrModelId(String id) => id.startsWith('tinyasr-');

final _languageCodes = {
  for (final codes in tinyAsrPackLanguages.values)
    for (final code in codes) code.toLowerCase(),
  'zh',
};

String? tinyAsrModelForLanguage(String code) {
  final base = code.trim().split(RegExp('[-_]')).first.toLowerCase();
  return switch (base) {
    'zh' => 'tinyasr-zh',
    'en' || 'es' || 'it' || 'pt' => 'tinyasr-en-es-it-pt',
    'ja' => 'tinyasr-ja',
    'ko' => 'tinyasr-ko',
    'fr' || 'de' => 'tinyasr-fr-de',
    'ru' || 'uk' => 'tinyasr-en-ru-uk',
    'nl' || 'sv' || 'no' || 'da' => 'tinyasr-nl-sv-no-da-is-af',
    'pl' || 'cs' || 'sk' => 'tinyasr-pl-cs-sk',
    'hu' || 'fi' || 'et' => 'tinyasr-hu-fi-et',
    'id' || 'ms' => 'tinyasr-id-ms',
    'lt' || 'lv' => 'tinyasr-lt-lv',
    'ar' => 'tinyasr-ar',
    'bg' => 'tinyasr-bg-sr-hr-bs-sl-mk',
    'el' => 'tinyasr-el',
    'hi' => 'tinyasr-hi-mr-ur',
    'ro' => 'tinyasr-ro-sq',
    'th' => 'tinyasr-th-lo',
    'tr' => 'tinyasr-tr-az',
    'vi' => 'tinyasr-vi',
    _ => null,
  };
}

ModelEntry? tinyAsrEntryForLanguage(ModelsState? models, String code) {
  final id = tinyAsrModelForLanguage(code);
  if (id == null || models == null) {
    return null;
  }
  for (final entry in models.entries) {
    if (entry.id == id) {
      return entry;
    }
  }
  return null;
}

bool matchesTinyAsrQuery(ModelEntry model, Catalog text, String rawQuery) {
  final query = rawQuery.trim().toLowerCase();
  if (query.isEmpty) {
    return true;
  }
  if (_languageCodes.contains(query)) {
    return tinyAsrModelForLanguage(query) == model.id;
  }
  if (model.id.toLowerCase().contains(query) ||
      model.name.toLowerCase().contains(query)) {
    return true;
  }
  if (model.description case final description?) {
    if (text.message(description).toLowerCase().contains(query)) {
      return true;
    }
  }
  final codes = tinyAsrPackLanguages[model.id] ?? const <String>[];
  for (final code in codes) {
    if (code.toLowerCase().contains(query) ||
        text.language(code).toLowerCase().contains(query)) {
      return true;
    }
  }
  return false;
}

bool matchesLanguageQuery(String code, Catalog text, String rawQuery) {
  final query = rawQuery.trim().toLowerCase();
  if (query.isEmpty) {
    return true;
  }
  if (code.isEmpty) {
    return false;
  }
  if (_languageCodes.contains(query)) {
    return code.toLowerCase() == query ||
        (query == 'zh' && code.toLowerCase().startsWith('zh-'));
  }
  return code.toLowerCase().contains(query) ||
      text.language(code).toLowerCase().contains(query);
}
