import 'dart:async';
import 'dart:ui';

final class Asking {
  Asking(this._changed);

  static const _within = Duration(seconds: 4);
  static const _doubleClick = Duration(milliseconds: 500);

  final VoidCallback _changed;
  final _since = Stopwatch();
  Timer? _timer;
  Object? _subject;

  bool about(Object subject) => _subject == subject;

  void press(Object subject, VoidCallback action) {
    if (!about(subject)) {
      _subject = subject;
      _since
        ..reset()
        ..start();
      _timer?.cancel();
      _timer = Timer(_within, stop);
      _changed();
    } else if (_since.elapsed > _doubleClick) {
      stop();
      action();
    }
  }

  void stop() {
    if (_subject != null) {
      _timer?.cancel();
      _subject = null;
      _changed();
    }
  }

  void dispose() => _timer?.cancel();
}
