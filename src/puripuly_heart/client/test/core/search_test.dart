import 'package:flutter_test/flutter_test.dart';
import 'package:puripuly_client/core/catalog.dart';
import 'package:puripuly_client/core/protocol.dart';
import 'package:puripuly_client/core/search.dart';

ModelEntry _model(String name, String description) => ModelEntry(
  id: name,
  name: name,
  description: Message(
    id: 'model_assets.description.$description',
    values: const {},
  ),
  purpose: 'asr',
  sizeBytes: 1,
  status: 'missing',
  progressPercent: null,
  failure: null,
  requiredFiles: const [],
  canDownload: true,
  canImport: false,
  canDelete: false,
  canCancel: false,
);

void main() {
  test('a language code finds that language alone', () {
    final text = Catalog('en');
    final codes = ['', ...text.languages];
    for (final code in text.languages) {
      expect(languagesMatching(text, codes, code), [code]);
    }
    expect(languagesMatching(text, codes, ' ZH '), ['zh-CN', 'zh-TW']);
  });

  test('a localized name finds its language', () {
    final text = Catalog('zh-CN');
    final codes = ['', ...text.languages];
    expect(languagesMatching(text, codes, '西班牙'), ['es']);
    expect(languagesMatching(text, codes, 'xyz'), isEmpty);
    expect(languagesMatching(text, codes, ' '), codes);
  });

  test('model search reads names and descriptions in any word order', () {
    final text = Catalog('en');
    final russian = _model('GigaAM', 'gigaam');
    final japanese = _model('Kanaria', 'kanaria_ja');
    final models = [russian, japanese];
    expect(modelsMatching(text, models, 'giga'), [russian]);
    expect(modelsMatching(text, models, 'cpu japanese'), [japanese]);
    expect(modelsMatching(text, models, 'kanaria russian'), isEmpty);
    expect(modelsMatching(text, models, ''), models);
  });
}
