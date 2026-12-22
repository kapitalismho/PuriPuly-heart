import 'dart:async';

import 'package:flutter/foundation.dart';

import '../core/protocol.dart';
import 'model.dart';

abstract class Choosing extends ChangeNotifier {
  Object? operator [](String key);
  FieldRule? rule(String key);
  Future<bool> write(Map<String, Object?> changes);

  Option? chosen(String key) {
    final value = this[key];
    return rule(key)?.options
        ?.where((option) => option.value == value)
        .firstOrNull;
  }
}

final class LiveChoosing extends Choosing {
  LiveChoosing(this.app) {
    app.core.settings.addListener(notifyListeners);
    app.core.choices.addListener(notifyListeners);
  }

  final AppModel app;

  @override
  Object? operator [](String key) => app.core.settings[key];

  @override
  FieldRule? rule(String key) => app.core.rule(key);

  @override
  Future<bool> write(Map<String, Object?> changes) => app.change(changes);
}

final class PresetChoosing extends Choosing {
  PresetChoosing(this.app, this.slot);

  final AppModel app;
  final int slot;
  final _wanted = <String, Object?>{};
  Map<String, FieldRule>? _rules;
  Future<void> _last = Future.value();
  int _looks = 0;

  PresetSlot? get entry => app.slot(slot);

  @override
  void addListener(VoidCallback listener) {
    if (!hasListeners) {
      app.core.presets.addListener(_changed);
      app.core.choices.addListener(_look);
      unawaited(_look());
    }
    super.addListener(listener);
  }

  @override
  void removeListener(VoidCallback listener) {
    super.removeListener(listener);
    if (!hasListeners) {
      app.core.presets.removeListener(_changed);
      app.core.choices.removeListener(_look);
    }
  }

  void _changed() {
    notifyListeners();
    unawaited(_look());
  }

  Future<void> _look() async {
    final look = ++_looks;
    final reply = await app.core.link.run('settings.preview', {
      'changes': const <String, Object?>{},
      'slot': slot,
    });
    final choices = reply.result?['choices'];
    if (look == _looks && choices is Map) {
      _rules = ChoicesState.fromJson(choices.cast<String, Object?>()).fields;
      notifyListeners();
    }
  }

  @override
  Object? operator [](String key) => _wanted.containsKey(key)
      ? _wanted[key]
      : entry?.values?[key] ?? app.core.settings[key];

  @override
  FieldRule? rule(String key) => _rules?[key] ?? app.core.rule(key);

  @override
  Future<bool> write(Map<String, Object?> changes) {
    _wanted.addAll(changes);
    notifyListeners();
    final done = _last.then((_) => _save(changes));
    _last = done;
    return done;
  }

  Future<bool> _save(Map<String, Object?> changes) async {
    final now = entry;
    if (now == null) {
      return false;
    }
    final done = await app.recorded(
      () => app.core.link.run('presets.save', {
        'slot': slot,
        'slot_revision': now.revision,
        'changes': changes,
        if (now.values != null) 'base': slot,
      }),
    );
    for (final MapEntry(:key, :value) in changes.entries) {
      if (_wanted[key] == value) {
        _wanted.remove(key);
      }
    }
    notifyListeners();
    return done;
  }
}
