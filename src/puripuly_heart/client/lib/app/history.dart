import 'package:flutter/foundation.dart';

import 'nav.dart';

typedef Facts = Map<String, Object?>;

bool sameFact(Object? a, Object? b) => switch ((a, b)) {
  (final List<Object?> x, final List<Object?> y) =>
    x.length == y.length &&
        x.indexed.every((item) => sameFact(item.$2, y[item.$1])),
  (final Map<Object?, Object?> x, final Map<Object?, Object?> y) =>
    x.length == y.length &&
        x.entries.every(
          (item) =>
              y.containsKey(item.key) && sameFact(item.value, y[item.key]),
        ),
  _ => a == b,
};

final class Edit {
  Edit(this.view, this.before, this.after, this.gesture);

  final Where view;
  final Facts before;
  final Facts after;
  final Object? gesture;

  Edit _only(Iterable<String> keys) => Edit(
    view,
    {for (final key in keys) key: before[key]},
    {for (final key in keys) key: after[key]},
    null,
  );
}

final class EditHistory {
  static const _kept = 200;

  final _undo = <Edit>[];
  final _redo = <Edit>[];

  @visibleForTesting
  int get length => _undo.length;

  static List<String> _changed(Facts before, Facts after) => [
    for (final key in after.keys)
      if (before.containsKey(key) && !sameFact(before[key], after[key])) key,
  ];

  Edit? record(Where view, Facts before, Facts after, {Object? gesture}) {
    final changed = _changed(before, after);
    if (changed.isEmpty) {
      return null;
    }
    final last = _undo.lastOrNull;
    if (gesture != null && last != null && identical(last.gesture, gesture)) {
      for (final key in changed) {
        last.before.putIfAbsent(key, () => before[key]);
        last.after[key] = after[key];
      }
      return last;
    }
    final edit = Edit(
      view,
      {for (final key in changed) key: before[key]},
      {for (final key in changed) key: after[key]},
      gesture,
    );
    _undo.add(edit);
    _redo.clear();
    if (_undo.length > _kept) {
      _undo.removeAt(0);
    }
    return edit;
  }

  void extend(Edit edit, Facts before, Facts after) {
    if (!_undo.contains(edit)) {
      return;
    }
    for (final key in _changed(before, after)) {
      edit.before.putIfAbsent(key, () => before[key]);
      edit.after[key] = after[key];
    }
  }

  void refuse(Facts before, Facts asked) {
    for (final key in _changed(before, asked)) {
      for (final edit in [..._undo]) {
        if (edit.before.containsKey(key)) {
          if (sameFact(edit.before[key], asked[key])) {
            edit.before[key] = before[key];
          }
          if (sameFact(edit.after[key], asked[key])) {
            edit.after[key] = before[key];
          }
          if (sameFact(edit.before[key], edit.after[key])) {
            edit.before.remove(key);
            edit.after.remove(key);
          }
        }
      }
    }
    _undo.removeWhere((edit) => edit.after.isEmpty);
  }

  Edit? takeUndo(Where view, Facts now) =>
      _take(_undo, _redo, view, now, (edit) => edit.after);

  Edit? takeRedo(Where view, Facts now) =>
      _take(_redo, _undo, view, now, (edit) => edit.before);

  Edit? _take(
    List<Edit> from,
    List<Edit> to,
    Where view,
    Facts now,
    Facts Function(Edit edit) expected,
  ) {
    while (true) {
      final index = from.lastIndexWhere((edit) => edit.view == view);
      if (index < 0) {
        return null;
      }
      final edit = from.removeAt(index);
      final current = [
        for (final MapEntry(:key, :value) in expected(edit).entries)
          if (now.containsKey(key) && sameFact(now[key], value)) key,
      ];
      if (current.isNotEmpty) {
        final part = edit._only(current);
        to.add(part);
        return part;
      }
    }
  }
}
