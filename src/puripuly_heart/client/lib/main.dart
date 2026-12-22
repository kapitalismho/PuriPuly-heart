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
  await (model.firstRun.value ? loadUiFonts() : loadUiFont(model.text.locale));
  runApp(AppWindow(model: model));
  model.start();
  await loadUiFonts();
}
