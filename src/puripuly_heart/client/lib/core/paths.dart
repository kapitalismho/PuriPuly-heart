import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';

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
  final source = _fromSource((folder) {
    final data = Directory('${folder.path}/src/puripuly_heart/data');
    return data.existsSync() ? data : null;
  });
  return source ?? installed;
}

T? _fromSource<T>(T? Function(Directory folder) look) {
  if (kReleaseMode) {
    return null;
  }
  final executable = File(Platform.resolvedExecutable).parent;
  for (final start in [executable, Directory.current]) {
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
  final python = _fromSource((folder) {
    final file = File('${folder.path}/.venv/Scripts/python.exe');
    return file.existsSync() ? file : null;
  });
  return python == null
      ? [installed.path]
      : [python.path, '-m', 'puripuly_heart.main'];
}

File settingsFile(List<String> arguments) {
  for (final (index, argument) in arguments.indexed) {
    if (argument == '--config' && index + 1 < arguments.length) {
      return File(arguments[index + 1]).absolute;
    }
    if (argument.startsWith('--config=')) {
      return File(argument.substring('--config='.length)).absolute;
    }
  }
  final environment = Platform.environment;
  final base = environment['LOCALAPPDATA'] ?? environment['APPDATA'];
  return File('$base\\puripuly-heart\\settings.json');
}
