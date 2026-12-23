import 'dart:ffi';
import 'dart:typed_data';

import 'catalog.dart';

@Native<
  Int32 Function(
    Pointer<Uint16>,
    Uint32,
    Pointer<Uint16>,
    Int32,
    Pointer<Uint16>,
    Int32,
    Pointer<Void>,
    Pointer<Void>,
    IntPtr,
  )
>(symbol: 'CompareStringEx', isLeaf: true)
external int _compareStrings(
  Pointer<Uint16> locale,
  int flags,
  Pointer<Uint16> first,
  int firstLength,
  Pointer<Uint16> second,
  int secondLength,
  Pointer<Void> version,
  Pointer<Void> reserved,
  int parameter,
);

const _equal = 2;

List<String> inReadingOrder(Catalog text, Iterable<String> languages) {
  final locale = Uint16List.fromList([...text.locale.codeUnits, 0]);
  final names = {
    for (final code in languages)
      code: Uint16List.fromList(text.language(code).codeUnits),
  };
  int compare(Uint16List first, Uint16List second) =>
      _compareStrings(
        locale.address,
        0,
        first.address,
        first.length,
        second.address,
        second.length,
        nullptr,
        nullptr,
        0,
      ) -
      _equal;
  return [...names.keys]..sort((a, b) => compare(names[a]!, names[b]!));
}
