import 'dart:convert';
import 'dart:io';

final Directory sharedData = _findSharedData();

Directory _findSharedData() {
  final override = Platform.environment['PURIPULY_HEART_DATA'];
  if (override != null) {
    return Directory(override);
  }
  final executable = File(Platform.resolvedExecutable).parent;
  final installed = Directory('${executable.path}/app/puripuly_heart/data');
  if (installed.existsSync()) {
    return installed;
  }
  final source = _above([executable, Directory.current], (folder) {
    final data = Directory('${folder.path}/src/puripuly_heart/data');
    return data.existsSync() ? data : null;
  });
  return source ?? installed;
}

T? _above<T>(List<Directory> starts, T? Function(Directory folder) look) {
  for (final start in starts) {
    for (var folder = start.absolute; ; folder = folder.parent) {
      final found = look(folder);
      if (found != null) {
        return found;
      }
      if (folder.parent.path == folder.path) {
        break;
      }
    }
  }
  return null;
}

List<String> coreCommand() {
  final override = Platform.environment['PURIPULY_HEART_CORE'];
  if (override != null) {
    return [for (final part in jsonDecode(override) as List) part as String];
  }
  final executable = File(Platform.resolvedExecutable).parent;
  final installed = File('${executable.path}/PuriPulyHeartCore.exe');
  if (installed.existsSync()) {
    return [installed.path];
  }
  final python = _above([executable, Directory.current], (folder) {
    final file = File('${folder.path}/.venv/Scripts/python.exe');
    return file.existsSync() ? file : null;
  });
  return python == null
      ? [installed.path]
      : [python.path, '-m', 'puripuly_heart.main'];
}

File settingsFile(List<String> arguments) {
  final option = arguments.indexOf('--config');
  if (option >= 0 && option + 1 < arguments.length) {
    return File(arguments[option + 1]).absolute;
  }
  final environment = Platform.environment;
  final base = environment['LOCALAPPDATA'] ?? environment['APPDATA'];
  return File('$base\\puripuly-heart\\settings.json');
}
