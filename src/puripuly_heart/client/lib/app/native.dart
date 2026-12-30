import 'package:flutter/services.dart';

import '../ui/covered.dart';

final class NativeWindow {
  NativeWindow() {
    _channel.setMethodCallHandler((call) async {
      switch (call.method) {
        case 'close':
          onClose?.call();
        case 'moved':
          onMoved?.call();
        case 'covered':
          covered.value = call.arguments as bool;
        case 'idle':
          onIdle?.call();
        default:
          onPanel?.call(call);
      }
    });
  }

  static const _channel = MethodChannel('puripuly/window');

  VoidCallback? onClose;
  VoidCallback? onIdle;
  ValueChanged<MethodCall>? onPanel;
  VoidCallback? onMoved;

  Future<void> ready() => _channel.invokeMethod('ready');
  Future<void> revision(int value) => _channel.invokeMethod('revision', value);
  Future<void> park([Map<String, String>? lease]) =>
      _channel.invokeMethod('park', lease);
  Future<void> drag() => _channel.invokeMethod('drag');
  Future<void> minimize() => _channel.invokeMethod('minimize');
  Future<void> retire() => _channel.invokeMethod('retire');
  Future<void> show() => _channel.invokeMethod('show');
  Future<void> destroy() => _channel.invokeMethod('destroy');
  Future<void> title(String text) => _channel.invokeMethod('title', text);
  Future<void> copySecret(String text) =>
      _channel.invokeMethod('copySecret', text);
  Future<bool> playing() async =>
      await _channel.invokeMethod<bool>('playing') ?? false;
  Future<bool> open(String target) async =>
      await _channel.invokeMethod<bool>('open', target) ?? false;
  Future<void> openFolder(String path) =>
      _channel.invokeMethod('openFolder', path);
  Future<String?> pickFolder(String title) =>
      _channel.invokeMethod<String>('pickFolder', title);

  Future<Map<String, Object?>> bounds() async =>
      (await _channel.invokeMapMethod<String, Object?>('bounds'))!;

  Future<Map<String, Object?>> setBounds(Rect bounds) async =>
      (await _channel.invokeMapMethod<String, Object?>('setBounds', {
        'x': bounds.left,
        'y': bounds.top,
        'width': bounds.width,
        'height': bounds.height,
      }))!;

  Future<bool> clickThrough({required bool enabled}) async =>
      await _channel.invokeMethod<bool>('clickThrough', enabled) ?? false;
}
