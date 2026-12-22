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
  Edit(this.place, this.before, this.after, this.gesture);

  final Place place;
  final Facts before;
  final Facts after;
  final Object? gesture;
}

final class EditHistory {
  static const _kept = 200;

  final _undo = <Edit>[];
  final _redo = <Edit>[];

  @visibleForTesting
  int get length => _undo.length;

  void record(Place place, Facts before, Facts after, {Object? gesture}) {
    final changed = [
      for (final key in after.keys)
        if (before.containsKey(key) && !sameFact(before[key], after[key])) key,
    ];
    if (changed.isEmpty) {
      return;
    }
    final last = _undo.lastOrNull;
    if (gesture != null && last != null && identical(last.gesture, gesture)) {
      for (final key in changed) {
        last.before.putIfAbsent(key, () => before[key]);
        last.after[key] = after[key];
      }
      return;
    }
    _undo.add(
      Edit(
        place,
        {for (final key in changed) key: before[key]},
        {for (final key in changed) key: after[key]},
        gesture,
      ),
    );
    _redo.clear();
    if (_undo.length > _kept) {
      _undo.removeAt(0);
    }
  }

  Edit? takeUndo(Place place, Facts now) =>
      _take(_undo, _redo, place, now, (edit) => edit.after);

  Edit? takeRedo(Place place, Facts now) =>
      _take(_redo, _undo, place, now, (edit) => edit.before);

  Edit? _take(
    List<Edit> from,
    List<Edit> to,
    Place place,
    Facts now,
    Facts Function(Edit edit) expected,
  ) {
    while (true) {
      final index = from.lastIndexWhere((edit) => edit.place == place);
      if (index < 0) {
        return null;
      }
      final edit = from.removeAt(index);
      final current = expected(edit).entries.every(
        (item) =>
            now.containsKey(item.key) && sameFact(now[item.key], item.value),
      );
      if (current) {
        to.add(edit);
        return edit;
      }
    }
  }
}
