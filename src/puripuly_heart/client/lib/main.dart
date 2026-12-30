import 'dart:ui';

import 'package:flutter/widgets.dart';

import 'app/model.dart';
import 'app/panel.dart';
import 'app/shell.dart';
import 'captions/caption_window.dart';
import 'ui/fonts.dart';

Future<void> main(List<String> arguments) async {
  if (arguments.firstOrNull == 'run-desktop-overlay') {
    return runCaptions();
  }
  final panel = arguments.firstOrNull == 'run-dashboard'
      ? PanelBinding()
      : null;
  if (panel == null) WidgetsFlutterBinding.ensureInitialized();
  final model = AppModel(arguments: arguments);
  final report = FlutterError.onError;
  FlutterError.onError = (details) {
    model.core.journal.write('$details');
    report?.call(details);
  };
  PlatformDispatcher.instance.onError = (error, stack) {
    model.core.journal.write('$error\n$stack');
    return false;
  };
  await model.greet();
  await loadUiFont(model.text.locale);
  runApp(
    panel == null
        ? AppWindow(model: model)
        : DashboardPanel(model: model, binding: panel),
  );
  model.start();
}
