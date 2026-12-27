import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:puripuly_client/core/protocol.dart';

void main() {
  test('invalid settings are rejected before reaching the window', () {
    final file = File('../../../protocol/values/view/base.json');
    final reference =
        jsonDecode(file.readAsStringSync()) as Map<String, Object?>;
    final values = reference['values']! as Map<String, Object?>;
    SettingsState decode(Map<String, Object?> fields) => SettingsState.fromJson(
      {'revision': 1, 'values': fields, 'withheld': <String>[]},
    );

    expect(decode(values).values.locale, values['locale']);
    expect(
      () => decode({...values}..remove('locale')),
      throwsA(isA<TypeError>()),
    );
    expect(
      () => decode({...values, 'photo.enabled': 1}),
      throwsA(isA<TypeError>()),
    );
    expect(
      () => decode({...values, 'overlay.mode': 'unknown'}),
      throwsStateError,
    );
  });
}
