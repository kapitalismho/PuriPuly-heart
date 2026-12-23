import 'dart:io';

final class Journal {
  Journal(Directory folder)
    : _file = File('${folder.path}/puripuly_heart_window.log');

  static const _limit = 512 * 1024;

  final File _file;

  void write(String text) {
    try {
      final full = _file.existsSync() && _file.lengthSync() > _limit;
      _file.writeAsStringSync(
        '${DateTime.now().toIso8601String()} $text\n',
        mode: full ? FileMode.write : FileMode.append,
      );
    } on FileSystemException {
      return;
    }
  }
}
