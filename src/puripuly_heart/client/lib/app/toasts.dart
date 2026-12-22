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
  });

  final String id;
  final String Function() text;
  final ToastTone tone;
  final String Function()? action;
  final void Function()? onAction;
  final void Function()? onGone;
  final Duration stay;
  final int priority;
}

final class Toasts extends ChangeNotifier {
  static const _quietFor = Duration(seconds: 30);

  final _waiting = <Toast>[];
  final _recent = <String, DateTime>{};
  Toast? current;
  Timer? _timer;

  void show(Toast toast) {
    _waiting.removeWhere((item) => item.id == toast.id);
    final now = current;
    if (now != null && now.id != toast.id && now.priority > toast.priority) {
      _waiting.add(toast);
      return;
    }
    if (now != null && now.id != toast.id && now.priority < toast.priority) {
      _waiting.insert(0, now);
    }
    _put(toast);
  }

  void _put(Toast? toast) {
    _timer?.cancel();
    current = toast;
    _timer = toast == null ? null : Timer(toast.stay, dismiss);
    notifyListeners();
  }

  void dismiss() {
    final gone = current;
    if (gone == null) {
      return;
    }
    _waiting.sort((a, b) => b.priority - a.priority);
    _put(_waiting.isEmpty ? null : _waiting.removeAt(0));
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
    final last = _recent[text];
    _recent
      ..removeWhere((_, at) => now.difference(at) > _quietFor)
      ..[text] = now;
    return last != null && now.difference(last) <= _quietFor;
  }

  @override
  void dispose() {
    _timer?.cancel();
    super.dispose();
  }
}
