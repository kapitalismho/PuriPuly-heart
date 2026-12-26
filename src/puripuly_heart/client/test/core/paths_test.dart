import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:puripuly_client/core/paths.dart';

void main() {
  test('a window from a checkout starts the core that was built last', () {
    final checkout = Directory.systemTemp.createTempSync('checkout');
    addTearDown(() => checkout.deleteSync(recursive: true));
    expect(builtCore(checkout), isNull);

    File build(String profile, DateTime at) =>
        File(
            '${checkout.path}/src/puripuly_heart/core/target/$profile/PuriPulyHeartCore.exe',
          )
          ..createSync(recursive: true)
          ..setLastModifiedSync(at);

    final release = build('release', DateTime(2026, 1, 1));
    expect(builtCore(checkout)?.path, release.path);
    final debug = build('debug', DateTime(2026, 1, 2));
    expect(builtCore(checkout)?.path, debug.path);
    build('release', DateTime(2026, 1, 3));
    expect(builtCore(checkout)?.path, release.path);
  });
}
