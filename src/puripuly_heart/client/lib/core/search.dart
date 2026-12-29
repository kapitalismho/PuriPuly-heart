import 'catalog.dart';
import 'protocol.dart';

List<String> languagesMatching(
  Catalog text,
  List<String> codes,
  String search,
) {
  final query = search.trim().toLowerCase();
  if (query.isEmpty) {
    return codes;
  }
  final exact = [
    for (final code in codes)
      if (code.toLowerCase() case final name
          when name == query || name.startsWith('$query-'))
        code,
  ];
  if (exact.isNotEmpty) {
    return exact;
  }
  return [
    for (final code in codes)
      if (code.toLowerCase().contains(query) ||
          text.language(code).toLowerCase().contains(query))
        code,
  ];
}

String modelName(Catalog text, ModelEntry model) {
  final key = 'local_stt.model.${model.id}';
  final name = text.has(key) ? text(key) : model.name;
  return name.replaceFirst(_build, '');
}

final _build = RegExp(r'\s(?:Q\d\S*|QAT\s.*)$');

List<ModelEntry> modelsMatching(
  Catalog text,
  List<ModelEntry> models,
  String search,
) {
  final query = search.trim().toLowerCase();
  if (query.isEmpty) {
    return models;
  }
  final words = query.split(_space);
  return [
    for (final model in models)
      if (words.every(_about(text, model).contains)) model,
  ];
}

String _about(Catalog text, ModelEntry model) => [
  model.name,
  modelName(text, model),
  if (model.description case final about?) text.message(about),
].join(' ').toLowerCase();

final _space = RegExp(r'\s+');
