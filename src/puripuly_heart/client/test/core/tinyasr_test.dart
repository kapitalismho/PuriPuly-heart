import 'package:flutter_test/flutter_test.dart';
import 'package:puripuly_client/core/catalog.dart';
import 'package:puripuly_client/core/protocol.dart';
import 'package:puripuly_client/core/tinyasr.dart';

void main() {
  final text = Catalog('zh-CN');

  test('shared TinyASR weights deduplicate across languages', () {
    expect(tinyAsrModelForLanguage('zh-CN'), 'tinyasr-zh');
    expect(tinyAsrModelForLanguage('zh-TW'), 'tinyasr-zh');
    expect(tinyAsrModelForLanguage('en'), 'tinyasr-en-es-it-pt');
    expect(tinyAsrModelForLanguage('en-US'), 'tinyasr-en-es-it-pt');
    expect(tinyAsrModelForLanguage('es'), 'tinyasr-en-es-it-pt');
    expect(tinyAsrModelForLanguage('it'), 'tinyasr-en-es-it-pt');
    expect(tinyAsrModelForLanguage('pt'), 'tinyasr-en-es-it-pt');
    expect(tinyAsrModelForLanguage('fr'), 'tinyasr-fr-de');
    expect(tinyAsrModelForLanguage('de'), 'tinyasr-fr-de');
    expect(tinyAsrModelForLanguage('ru'), 'tinyasr-en-ru-uk');
    expect(tinyAsrModelForLanguage('uk'), 'tinyasr-en-ru-uk');
    expect(tinyAsrModelForLanguage('ca'), isNull);
  });

  test('priority order places CJK and English first', () {
    expect(tinyAsrPriorityLanguages, ['zh-CN', 'zh-TW', 'en', 'ja', 'ko']);
  });

  test('each language code selects only its own entry and pack', () {
    final codes = tinyAsrPackLanguages.values.expand((pack) => pack).toList();
    expect(tinyAsrPackLanguages, hasLength(19));
    expect(codes.toSet(), hasLength(34));
    for (final pack in tinyAsrPackLanguages.entries) {
      for (final code in pack.value) {
        expect(tinyAsrModelForLanguage(code), pack.key);
        expect(codes.where((item) => matchesLanguageQuery(item, text, code)), [
          code,
        ]);
      }
    }
    expect(codes.where((item) => matchesLanguageQuery(item, text, 'zh')), [
      'zh-CN',
      'zh-TW',
    ]);
  });

  test('TinyASR pack and language search matches localized names and codes', () {
    final entry = ModelEntry(
      id: 'tinyasr-en-es-it-pt',
      name: 'TinyASR · EN / ES / IT / PT',
      description: const Message(
        id: 'model_assets.description.tinyasr_en_es_it_pt',
        values: {},
      ),
      purpose: 'asr',
      sizeBytes: 32201841,
      status: 'installed',
      progressPercent: null,
      failure: null,
      requiredFiles: const ['en-es-it-pt.tzf.gz'],
      canDownload: true,
      canImport: true,
      canDelete: true,
      canCancel: false,
    );
    final models = ModelsState(busy: false, blocked: null, entries: [entry]);

    expect(tinyAsrEntryForLanguage(models, 'es')?.status, 'installed');
    expect(tinyAsrEntryForLanguage(models, 'pt')?.id, 'tinyasr-en-es-it-pt');
    expect(matchesTinyAsrQuery(entry, text, '西班牙'), isTrue);
    expect(matchesTinyAsrQuery(entry, text, 'it'), isTrue);
    expect(matchesTinyAsrQuery(entry, text, 'ar'), isFalse);
    expect(matchesTinyAsrQuery(entry, text, '日语'), isFalse);
    expect(matchesLanguageQuery('fr', text, 'fr'), isTrue);
    expect(matchesLanguageQuery('de', text, 'de'), isTrue);
    expect(matchesLanguageQuery('de', text, 'ja'), isFalse);
  });
}
