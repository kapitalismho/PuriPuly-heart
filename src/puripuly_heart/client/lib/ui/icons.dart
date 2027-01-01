import 'package:flutter/widgets.dart';

import 'fonts.dart';
import 'slab.dart';

abstract final class Icons$ {
  static const _family = materialIcons;
  static const dashboard = IconData(0xe2ea, fontFamily: _family);
  static const chat = IconData(0xe155, fontFamily: _family);
  static const settings = IconData(0xe57f, fontFamily: _family);
  static const back = IconData(0xf572, fontFamily: _family);
  static const about = IconData(0xe33d, fontFamily: _family);
  static const mic = IconData(0xe3e1, fontFamily: _family);
  static const headset = IconData(0xe510, fontFamily: _family);
  static const translate = IconData(0xe67b, fontFamily: _family);
  static const captions = IconData(0xe619, fontFamily: _family);
  static const link = IconData(0xe380, fontFamily: _family);
  static const photo = IconData(0xf008d, fontFamily: _family);
  static const hubTranslation = IconData(0xf0250, fontFamily: _family);
  static const hubPhoto = IconData(0xf120, fontFamily: _family);
  static const hubOverlay = IconData(0xf3fd, fontFamily: _family);
  static const hubGeneral = IconData(0xf0258, fontFamily: _family);
  static const hubAudio = IconData(0xf8bd, fontFamily: _family);
  static const hubPresets = IconData(0xf157, fontFamily: _family);
  static const hubVoice = IconData(0xf7bd, fontFamily: _family);
  static const room = IconData(0xf8b2, fontFamily: _family);
  static const bolt = IconData(0xf5ca, fontFamily: _family);
  static const minus = IconData(0xf00f1, fontFamily: _family);
  static const add = IconData(0xe047, fontFamily: _family);
  static const plus = IconData(0xf537, fontFamily: _family);
  static const minimize = IconData(0xe516, fontFamily: _family);
  static const close = IconData(0xe16a, fontFamily: _family);
  static const darkMode = IconData(0xef9f, fontFamily: _family);
  static const lightMode = IconData(0xf162, fontFamily: _family);
  static const replay = IconData(0xe523, fontFamily: _family);
  static const visible = IconData(0xf0293, fontFamily: _family);
  static const hidden = IconData(0xf0292, fontFamily: _family);
}

class Glyph extends StatelessWidget {
  const Glyph(this.icon, {super.key, required this.size, this.color});

  final IconData icon;
  final double size;
  final Color? color;

  @override
  Widget build(BuildContext context) => ExcludeSemantics(
    child: RichText(
      text: TextSpan(
        text: String.fromCharCode(icon.codePoint),
        style: TextStyle(
          inherit: false,
          fontFamily: materialIcons,
          fontSize: size,
          height: 1,
          color: color ?? Ink.of(context),
          textBaseline: TextBaseline.alphabetic,
          leadingDistribution: TextLeadingDistribution.even,
        ),
      ),
    ),
  );
}

enum Drawn {
  key(
    'M21 10h-8.35A5.99 5.99 0 0 0 7 6a6 6 0 1 0 5.65 8H13l2 2 2-2 2 2 4-4.04zM7 15a3 3 0 1 1 0-6 3 3 0 0 1 0 6z',
  ),
  pen(
    'M3 17.25V21h3.75L17.81 9.94l-3.75-3.75zM20.71 7.04a1 1 0 0 0 0-1.41l-2.34-2.34a1 1 0 0 0-1.41 0l-1.83 1.83 3.75 3.75z',
  ),
  down('M20 12l-1.41-1.41L13 16.17V4h-2v12.17l-5.58-5.59L4 12l8 8 8-8z'),
  back('M20 11H7.83l5.59-5.59L12 4l-8 8 8 8 1.41-1.41L7.83 13H20v-2z'),
  cross(
    'M19 6.41L17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z',
  ),
  clipboard(
    'M19 2h-4.18C14.4.84 13.3 0 12 0S9.6.84 9.18 2H5c-1.1 0-2 .9-2 2v16c0 1.1.9 2 2 2h14c1.1 0 2-.9 2-2V4c0-1.1-.9-2-2-2zm-7 0c.55 0 1 .45 1 1s-.45 1-1 1-1-.45-1-1 .45-1 1-1zm7 18H5V4h2v3h10V4h2v16z',
  ),
  mute(
    'M19 11h-1.7c0 .74-.16 1.43-.43 2.05l1.23 1.23c.56-.98.9-2.09.9-3.28zm-4.02.17c0-.06.02-.11.02-.17V5c0-1.66-1.34-3-3-3S9 3.34 9 5v.18l5.98 5.99zM4.27 3L3 4.27l6.01 6.01V11c0 1.66 1.33 3 2.99 3 .22 0 .44-.03.65-.08l1.66 1.66c-.71.33-1.5.52-2.31.52-2.76 0-5.3-2.1-5.3-5.1H5c0 3.41 2.72 6.23 6 6.72V21h2v-3.28c.91-.13 1.77-.45 2.54-.9L19.73 21 21 19.73 4.27 3z',
  ),
  bars('M5 9.2h3V19H5zM10.6 5h2.8v14h-2.8zm5.6 8H19v6h-2.8z'),
  bell(
    'M12 22c1.1 0 2-.9 2-2h-4c0 1.1.89 2 2 2zm6-6v-5c0-3.07-1.64-5.64-4.5-6.32V4c0-.83-.67-1.5-1.5-1.5s-1.5.67-1.5 1.5v.68C7.63 5.36 6 7.92 6 11v5l-2 2v1h16v-1l-2-2z',
  ),
  chip(
    'M15 9H9v6h6V9zm-2 4h-2v-2h2v2zm8-2V9h-2V7c0-1.1-.9-2-2-2h-2V3h-2v2h-2V3H9v2H7c-1.1 0-2 .9-2 2v2H3v2h2v2H3v2h2v2c0 1.1.9 2 2 2h2v2h2v-2h2v2h2v-2h2c1.1 0 2-.9 2-2v-2h2v-2h-2v-2h2zm-4 6H7V7h10v10z',
  ),
  store(
    'M20 2H4c-1 0-2 .9-2 2v3.01c0 .72.43 1.34 1 1.69V20c0 1.1 1.1 2 2 2h14c.9 0 2-.9 2-2V8.7c.57-.35 1-.97 1-1.69V4c0-1.1-1-2-2-2zm-5 12H9v-2h6v2zm5-7H4V4h16v3z',
  ),
  history(
    'M21 6h-2v9H6v2c0 .55.45 1 1 1h11l4 4V7c0-.55-.45-1-1-1zm-4 6V3c0-.55-.45-1-1-1H3c-.55 0-1 .45-1 1v14l4-4h10c.55 0 1-.45 1-1z',
  ),
  folder(
    'M10 4H4c-1.1 0-1.99.9-1.99 2L2 18c0 1.1.9 2 2 2h16c1.1 0 2-.9 2-2V8c0-1.1-.9-2-2-2h-8l-2-2z',
  ),
  fresh(
    'M17.65 6.35A7.958 7.958 0 0 0 12 4c-4.42 0-7.99 3.58-7.99 8s3.57 8 7.99 8c3.73 0 6.84-2.55 7.73-6h-2.08A5.99 5.99 0 0 1 12 18c-3.31 0-6-2.69-6-6s2.69-6 6-6c1.66 0 3.14.69 4.22 1.78L13 11h7V4l-2.35 2.35z',
  ),
  shield('M12 1L3 5v6c0 5.55 3.84 10.74 9 12 5.16-1.26 9-6.45 9-12V5l-9-4z'),
  hand(
    'M23 5.5V20c0 2.2-1.8 4-4 4h-7.3c-1.08 0-2.1-.43-2.85-1.19L1 14.83s1.26-1.23 1.3-1.25c.22-.19.49-.29.79-.29.22 0 .42.06.6.16.04.01 4.31 2.46 4.31 2.46V4c0-.83.67-1.5 1.5-1.5S11 3.17 11 4v7h1V1.5c0-.83.67-1.5 1.5-1.5S15 .67 15 1.5V11h1V2.5c0-.83.67-1.5 1.5-1.5s1.5.67 1.5 1.5V11h1V5.5c0-.83.67-1.5 1.5-1.5s1.5.67 1.5 1.5z',
  ),
  headset(
    'M4.5 4.5h15c1.93 0 3.5 1.57 3.5 3.5v8c0 1.93-1.57 3.5-3.5 3.5h-2.7c-1 0-1.95-.43-2.6-1.18l-1.3-1.49c-.48-.55-1.32-.55-1.8 0l-1.3 1.49c-.65.75-1.6 1.18-2.6 1.18H4.5C2.57 19.5 1 17.93 1 16V8c0-1.93 1.57-3.5 3.5-3.5zM7 8.9a2.6 2.6 0 1 0 0 5.2 2.6 2.6 0 0 0 0-5.2zM17 8.9a2.6 2.6 0 1 0 0 5.2 2.6 2.6 0 0 0 0-5.2z',
  ),
  arrow('M16.01 11H4v2h12.01v3L20 12l-3.99-4v3z'),
  swap('M6.99 11L3 15l3.99 4v-3H14v-2H6.99zM21 9l-3.99-4v3H10v2h7.01v3z'),
  go(
    'M5 13h11.17l-4.88 4.88 1.42 1.42L20 12l-7.29-7.29-1.41 1.41L16.17 11H5v2z',
  ),
  bubble('M20 2H4c-1.1 0-2 .9-2 2v18l4-4h14c1.1 0 2-.9 2-2V4c0-1.1-.9-2-2-2z');

  const Drawn(this.data);

  final String data;

  static final _paths = <Drawn, Path>{};

  Path get path => _paths[this] ??= svgPath(data);
}

class DrawnIcon extends StatelessWidget {
  const DrawnIcon(this.icon, {super.key, required this.size, this.color});

  final Drawn icon;
  final double size;
  final Color? color;

  @override
  Widget build(BuildContext context) => CustomPaint(
    size: Size.square(size),
    painter: _DrawnPainter(icon, color ?? Ink.of(context)),
  );
}

class _DrawnPainter extends CustomPainter {
  const _DrawnPainter(this.icon, this.color);

  final Drawn icon;
  final Color color;

  @override
  void paint(Canvas canvas, Size size) {
    canvas
      ..save()
      ..scale(size.width / 24, size.height / 24)
      ..drawPath(icon.path, Paint()..color = color)
      ..restore();
  }

  @override
  bool shouldRepaint(_DrawnPainter old) =>
      old.icon != icon || old.color != color;
}

Path svgPath(String data) {
  final path = Path();
  final tokens = _token.allMatches(data).map((match) => match[0]!).toList();
  var index = 0;
  var command = '';
  var x = 0.0, y = 0.0;
  var startX = 0.0, startY = 0.0;
  var controlX = 0.0, controlY = 0.0;
  var previous = '';

  double number() => double.parse(tokens[index++]);

  while (index < tokens.length) {
    if (_letter.hasMatch(tokens[index])) {
      command = tokens[index++];
    }
    final relative = command == command.toLowerCase();
    final dx = relative ? x : 0.0;
    final dy = relative ? y : 0.0;
    final kind = command.toUpperCase();
    switch (kind) {
      case 'M':
        x = dx + number();
        y = dy + number();
        path.moveTo(x, y);
        startX = x;
        startY = y;
        command = relative ? 'l' : 'L';
      case 'L':
        x = dx + number();
        y = dy + number();
        path.lineTo(x, y);
      case 'H':
        x = dx + number();
        path.lineTo(x, y);
      case 'V':
        y = dy + number();
        path.lineTo(x, y);
      case 'C':
      case 'S':
        final smooth = kind == 'S';
        final firstX = smooth
            ? ('CS'.contains(previous) ? 2 * x - controlX : x)
            : dx + number();
        final firstY = smooth
            ? ('CS'.contains(previous) ? 2 * y - controlY : y)
            : dy + number();
        controlX = dx + number();
        controlY = dy + number();
        x = dx + number();
        y = dy + number();
        path.cubicTo(firstX, firstY, controlX, controlY, x, y);
      case 'Q':
        controlX = dx + number();
        controlY = dy + number();
        x = dx + number();
        y = dy + number();
        path.quadraticBezierTo(controlX, controlY, x, y);
      case 'A':
        final radius = Radius.elliptical(number(), number());
        final rotation = number();
        final large = number() != 0;
        final clockwise = number() != 0;
        x = dx + number();
        y = dy + number();
        path.arcToPoint(
          Offset(x, y),
          radius: radius,
          rotation: rotation,
          largeArc: large,
          clockwise: clockwise,
        );
      case 'Z':
        path.close();
        x = startX;
        y = startY;
      default:
        throw FormatException('unsupported path command', data, index);
    }
    previous = kind;
  }
  return path;
}

final _token = RegExp(r'[a-zA-Z]|[-+]?(?:\d+\.?\d*|\.\d+)(?:e[-+]?\d+)?');
final _letter = RegExp('[a-zA-Z]');
