import 'dart:typed_data';
import 'dart:ui';

const _patience = Duration(milliseconds: 1500);
const _between = Duration(milliseconds: 25);
const _prompt = Duration(milliseconds: 6);
const _enough = 4;

Future<void> graphicsReady() async {
  final waited = Stopwatch()..start();
  var prompt = 0;
  while (prompt < _enough && waited.elapsed < _patience) {
    await Future<void>.delayed(_between);
    final asked = Stopwatch()..start();
    await _upload();
    prompt = asked.elapsed < _prompt ? prompt + 1 : 0;
  }
}

Future<void> _upload() async {
  final pixel = await ImmutableBuffer.fromUint8List(Uint8List(4));
  final descriptor = ImageDescriptor.raw(
    pixel,
    width: 1,
    height: 1,
    pixelFormat: PixelFormat.rgba8888,
  );
  final codec = await descriptor.instantiateCodec();
  final frame = await codec.getNextFrame();
  frame.image.dispose();
  codec.dispose();
  descriptor.dispose();
  pixel.dispose();
}
