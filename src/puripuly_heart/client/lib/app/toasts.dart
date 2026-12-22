import 'dart:async';

import 'package:flutter/foundation.dart';

import '../core/protocol.dart';

enum ToastTone { plain, hot, warn }

final class Toast {
  const Toast({
    required this.id,
    required this.text,
    this.tone = ToastTone.plain,
    this.action,
    this.onAction,
    this.onGone,
    this.stay = const Duration(seconds: 4),
    this.priority = 1,
    this.background = false,
  });

  final String id;
  final String Function() text;
  final ToastTone tone;
  final String Function()? action;
  final void Function()? onAction;
  final void Function()? onGone;
  final Duration stay;
  final int priority;
  final bool background;
}

final class Toasts extends ChangeNotifier {
  static const _quietFor = Duration(seconds: 30);

  final _waiting = <Toast>[];
  final _recent = <String, DateTime>{};
  Toast? current;
  Timer? _timer;
  bool _covered = false;
  bool _firstRun = false;
  bool over = false;

  set firstRun(bool value) {
    if (value == _firstRun) {
      return;
    }
    _firstRun = value;
    if (!value && current == null) {
      _put(_next());
    }
  }

  set covered(bool value) {
    if (value == _covered) {
      return;
    }
    _covered = value;
    if (current == null || over) {
      return;
    }
    if (value) {
      _timer?.cancel();
    } else {
      _timer = Timer(current!.stay, dismiss);
    }
  }

  void show(Toast toast) {
    _waiting.removeWhere((item) => item.id == toast.id);
    if (_firstRun && toast.background) {
      _waiting.add(toast);
      return;
    }
    final now = current;
    if (now != null && now.id != toast.id) {
      if (now.priority > toast.priority) {
        _waiting.add(toast);
        return;
      }
      if (now.priority < toast.priority || now.onGone != null) {
        _waiting.insert(0, now);
      }
    }
    _put(toast);
  }

  void _put(Toast? toast) {
    _timer?.cancel();
    current = toast;
    over = _covered || _firstRun;
    _timer = toast == null ? null : Timer(toast.stay, dismiss);
    notifyListeners();
  }

  Toast? _next() {
    _waiting.sort((a, b) => b.priority - a.priority);
    final next = _waiting
        .where((toast) => !_firstRun || !toast.background)
        .firstOrNull;
    _waiting.remove(next);
    return next;
  }

  void dismiss() {
    final gone = current;
    if (gone == null) {
      return;
    }
    _put(_next());
    gone.onGone?.call();
  }

  void remove(String id) {
    _waiting.removeWhere((item) => item.id == id);
    if (current?.id == id) {
      dismiss();
    }
  }

  bool repeated(Alert alert, String text) {
    final now = DateTime.now();
    _recent.removeWhere((_, at) => now.difference(at) > _quietFor);
    if (_recent.containsKey(text)) {
      return true;
    }
    _recent[text] = now;
    return false;
  }

  @override
  void dispose() {
    _timer?.cancel();
    super.dispose();
  }
}
