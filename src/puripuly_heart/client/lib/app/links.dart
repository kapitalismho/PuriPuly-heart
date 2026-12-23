const repositoryUrl = 'https://github.com/kapitalismho/PuriPuly-heart';
const contactUrl = 'https://x.com/kapitalismho';
const chatGptUsageUrl = 'https://chatgpt.com/settings/usage';

String apiGuideUrl(String locale) {
  final (path, anchor) = switch (locale) {
    'ko' => ('docs/readme/README.ko.md', '자신의-api-키-사용하기'),
    'zh-CN' => ('docs/readme/README.zh-CN.md', '使用您自己的-api-密钥'),
    'ja' => ('docs/readme/README.ja.md', '自分のapiキーを使う'),
    'ru' => ('docs/readme/README.ru.md', 'свои-api-ключи'),
    _ => ('README.md', 'using-your-own-api-keys'),
  };
  return Uri.parse('$repositoryUrl/blob/dev/$path#$anchor').toString();
}
