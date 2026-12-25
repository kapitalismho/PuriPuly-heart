import 'dart:ui';

import 'package:flutter/widgets.dart';

import 'app/model.dart';
import 'app/shell.dart';
import 'captions/caption_window.dart';
import 'ui/fonts.dart';

Future<void> main(List<String> arguments) async {
  if (arguments.firstOrNull == 'run-desktop-overlay') {
    return runCaptions(arguments);
  }
  WidgetsFlutterBinding.ensureInitialized();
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
  await (model.intro.value == null
      ? loadUiFont(model.text.locale)
      : loadUiFonts());
  runApp(AppWindow(model: model));
  model.start();
  await loadUiFonts();
}
