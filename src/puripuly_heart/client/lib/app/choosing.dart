import 'dart:async';

import 'package:flutter/foundation.dart';

import '../core/link.dart';
import '../core/protocol.dart';
import '../ui/press.dart';
import 'model.dart';
import 'nav.dart';

abstract class Choosing extends ChangeNotifier {
  Object? operator [](String key);
  FieldRule? rule(String key);
  bool withheld(String key);
  Future<Reply> save(Map<String, Object?> changes, {Where? view});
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
  bool withheld(String key) => app.core.settings.withheld.contains(key);

  @override
  Future<Reply> save(Map<String, Object?> changes, {Where? view}) =>
      app.save(changes, view: view);

  @override
  Future<bool> write(Map<String, Object?> changes) => app.change(changes);
}

final class PresetChoosing extends Choosing {
  PresetChoosing(this.app, this.slot);

  final AppModel app;
  final int slot;
  final _wanted = <String, Object?>{};
  Map<String, Object?> _values = const {};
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
    if ((look, reply.result)
        case (
          final at,
          {'values': final Map values, 'choices': final Map choices},
        )
        when at == _looks) {
      _values = values.cast();
      _rules = ChoicesState.fromJson(choices.cast()).fields;
      notifyListeners();
    }
  }

  @override
  Object? operator [](String key) => _wanted.containsKey(key)
      ? _wanted[key]
      : entry?.values?[key] ?? _values[key] ?? app.core.settings[key];

  @override
  FieldRule? rule(String key) => _rules?[key] ?? app.core.rule(key);

  @override
  bool withheld(String key) => false;

  @override
  Future<Reply> save(Map<String, Object?> changes, {Where? view}) =>
      _queue(changes, view: view);

  @override
  Future<bool> write(Map<String, Object?> changes) async {
    final origin = PressOrigin.current;
    return app.report(await save(changes), origin: origin);
  }

  Future<bool> swap(int row) async =>
      app.report(await _queue(const {}, swap: row == 0 ? 'self' : 'peer'));

  Future<Reply> _queue(
    Map<String, Object?> changes, {
    String? swap,
    Where? view,
  }) {
    final from = view ?? app.nav.view;
    _wanted.addAll(changes);
    notifyListeners();
    final done = _last.then((_) => _save(changes, swap, from));
    _last = done;
    return done;
  }

  Future<Reply> _save(
    Map<String, Object?> changes,
    String? swap,
    Where view,
  ) async {
    final reply = await app.record(() async {
      final now = entry;
      if (now == null) {
        return Reply.lost;
      }
      return app.core.send('presets.save', {
        'slot': slot,
        'slot_revision': now.revision,
        'changes': changes,
        'swap': ?swap,
        if (now.values != null) 'base': slot,
      });
    }, view: view);
    if (reply.done) {
      _values = {..._values, ...changes};
    }
    for (final MapEntry(:key, :value) in changes.entries) {
      if (_wanted[key] == value) {
        _wanted.remove(key);
      }
    }
    notifyListeners();
    return reply;
  }
}
