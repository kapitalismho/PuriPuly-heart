import 'dart:math' as math;

import 'package:flutter/widgets.dart';

import '../core/catalog.dart';
import 'fonts.dart';
import 'gesture_art.dart';
import 'icons.dart';
import 'stroke_text.dart';
import 'tokens.dart';

const photoGuideSceneCount = 4;

typedef PhotoGuideSample = ({
  String original,
  String originalLocale,
  String translated,
  String translatedLocale,
  bool matchedTarget,
});

String? photoGuideSampleLocale(String code) {
  final normalized = code.trim().replaceAll('_', '-');
  if (normalized.isEmpty) {
    return null;
  }
  final lower = normalized.toLowerCase();
  if (lower == 'zh-tw' || lower == 'zh-hk' || lower == 'zh-hant') {
    return null;
  }
  if (lower == 'zh' || lower == 'zh-cn' || lower.startsWith('zh-hans')) {
    return 'zh-CN';
  }
  final base = lower.split('-').first;
  return switch (base) {
    'en' || 'ko' || 'ja' || 'ru' => base,
    _ => null,
  };
}

PhotoGuideSample resolvePhotoGuideSample(Catalog text, String sourceCode) {
  final matched = photoGuideSampleLocale(sourceCode);
  final translatedLocale = matched ?? text.locale;
  final translated = matched == null
      ? text('settings.photo.sample_sign')
      : Catalog(matched)('settings.photo.sample_sign');
  final originalLocale = translatedLocale == 'ja' ? 'ko' : 'ja';
  final original = originalLocale == 'ko' ? '어서 오세요' : 'いらっしゃいませ';
  return (
    original: original,
    originalLocale: originalLocale,
    translated: translated,
    translatedLocale: translatedLocale,
    matchedTarget: matched != null,
  );
}

class ShopPainter extends CustomPainter {
  const ShopPainter(this.tones);

  final Tones tones;

  static final _awning = svgPath(
    'M34 74H254V96Q240 112 226 96Q212 112 198 96Q184 112 170 96Q157 112 144 96'
    'Q130 112 116 96Q102 112 88 96Q75 112 62 96Q48 112 34 96Z',
  );

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint();
    void box(double x, double y, double w, double h, double r) =>
        canvas.drawRRect(
          RRect.fromLTRBR(x, y, x + w, y + h, Radius.circular(r)),
          paint,
        );
    paint.color = tones.tonal;
    canvas.drawRect(Offset.zero & size, paint);
    paint.color = tones.skin;
    box(34, 20, 220, 200, 10);
    paint.color = tones.primary.withValues(alpha: .75);
    canvas.drawPath(_awning, paint);
    paint.color = tones.panel.withValues(alpha: .8);
    box(62, 130, 64, 90, 6);
    box(150, 130, 78, 46, 6);
  }

  @override
  bool shouldRepaint(ShopPainter old) => old.tones != tones;
}

class PhotoGuideStagePainter extends CustomPainter {
  PhotoGuideStagePainter({
    required this.clock,
    required this.tones,
    required this.text,
    required this.selfCode,
    required this.selfLanguage,
  }) : sample = resolvePhotoGuideSample(text, selfCode),
       super(repaint: clock);

  final Animation<double> clock;
  final Tones tones;
  final Catalog text;
  final String selfCode;
  final String selfLanguage;
  final PhotoGuideSample sample;

  TextStyle _style(double size, Color color, {String? locale}) => uiTextStyle(
    locale ?? text.locale,
    color,
  ).copyWith(fontSize: size, height: 1.15);

  void _paintText(
    Canvas canvas,
    String value,
    Offset center,
    double size,
    Color color, {
    double maxWidth = 260,
    String? locale,
    bool centerAlign = true,
  }) {
    final base = _style(size, color, locale: locale);
    final fitted = lineSize(value, base, width: maxWidth, size: size);
    final painter = TextPainter(
      text: TextSpan(
        text: value,
        style: base.copyWith(fontSize: fitted),
      ),
      textDirection: TextDirection.ltr,
      maxLines: 1,
    )..layout();
    final offset = centerAlign
        ? Offset(center.dx - painter.width / 2, center.dy - painter.height / 2)
        : Offset(center.dx, center.dy - painter.height / 2);
    painter.paint(canvas, offset);
    painter.dispose();
  }

  void _paintGlyph(
    Canvas canvas,
    IconData icon,
    Offset center,
    double size,
    Color color,
  ) {
    final painter = TextPainter(
      text: TextSpan(
        text: String.fromCharCode(icon.codePoint),
        style: TextStyle(
          inherit: false,
          fontFamily: materialIcons,
          fontSize: size,
          height: 1,
          color: color,
          textBaseline: TextBaseline.alphabetic,
          leadingDistribution: TextLeadingDistribution.even,
        ),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    painter.paint(
      canvas,
      Offset(center.dx - painter.width / 2, center.dy - painter.height / 2),
    );
    painter.dispose();
  }

  void _paintDrawn(
    Canvas canvas,
    Drawn icon,
    Offset center,
    double size,
    Color color,
  ) {
    canvas
      ..save()
      ..translate(center.dx - size / 2, center.dy - size / 2)
      ..scale(size / 24, size / 24)
      ..drawPath(icon.path, Paint()..color = color)
      ..restore();
  }

  void _paintSlab(
    Canvas canvas,
    Rect rect, {
    required double radius,
    required double depth,
    required Color face,
    required Color edge,
  }) {
    final shape = RRect.fromRectAndRadius(rect, Radius.circular(radius));
    if (depth > 0.1) {
      canvas.drawRRect(shape.shift(Offset(0, depth)), Paint()..color = edge);
    }
    canvas.drawRRect(shape, Paint()..color = face);
  }

  void _paintPill(
    Canvas canvas,
    Offset center,
    double width,
    double height,
    String label, {
    required Color fill,
    required Color ink,
    Color? border,
    double fontSize = 18,
    IconData? icon,
    Drawn? drawn,
  }) {
    final rect = Rect.fromCenter(center: center, width: width, height: height);
    final shape = RRect.fromRectAndRadius(rect, Radius.circular(height / 2));
    canvas.drawRRect(shape, Paint()..color = fill);
    if (border != null) {
      canvas.drawRRect(
        shape,
        Paint()
          ..style = PaintingStyle.stroke
          ..strokeWidth = 2.5
          ..color = border,
      );
    }
    final hasArt = icon != null || drawn != null;
    if (icon != null) {
      _paintGlyph(
        canvas,
        icon,
        Offset(rect.left + 22, center.dy),
        height * .52,
        ink,
      );
    } else if (drawn != null) {
      _paintDrawn(
        canvas,
        drawn,
        Offset(rect.left + 22, center.dy),
        height * .52,
        ink,
      );
    }
    _paintText(
      canvas,
      label,
      Offset(hasArt ? center.dx + 12 : center.dx, center.dy),
      fontSize,
      ink,
      maxWidth: width - (hasArt ? 48 : 24),
    );
  }

  void _paintCheck(
    Canvas canvas,
    Offset center,
    double radius,
    Color bg,
    Color fg,
  ) {
    canvas.drawCircle(center, radius, Paint()..color = bg);
    final path = Path()
      ..moveTo(center.dx - radius * .44, center.dy + radius * .02)
      ..lineTo(center.dx - radius * .12, center.dy + radius * .36)
      ..lineTo(center.dx + radius * .46, center.dy - radius * .32);
    canvas.drawPath(
      path,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = radius * .24
        ..strokeCap = StrokeCap.round
        ..strokeJoin = StrokeJoin.round
        ..color = fg,
    );
  }

  void _paintWristIcon(
    Canvas canvas,
    Offset center,
    double size, {
    required bool glowing,
    required double alpha,
  }) {
    if (alpha <= 0) {
      return;
    }
    canvas.save();
    if (alpha < 1) {
      canvas.saveLayer(
        Rect.fromCenter(center: center, width: size * 2.4, height: size * 2.4),
        Paint()..color = Color.fromRGBO(0, 0, 0, alpha),
      );
    }
    final bg = tones.dark ? const Color(0xff232838) : const Color(0xff383344);
    final ink = const Color(0xffebf5ff);
    final outer = Rect.fromCenter(center: center, width: size, height: size);
    canvas.drawRRect(
      RRect.fromRectAndRadius(outer.inflate(8), Radius.circular(size * .22)),
      Paint()..color = bg.withValues(alpha: .9),
    );
    if (glowing) {
      canvas.drawRRect(
        RRect.fromRectAndRadius(outer.inflate(14), Radius.circular(size * .28)),
        Paint()
          ..style = PaintingStyle.stroke
          ..strokeWidth = 4.5
          ..color = tones.primary,
      );
    }
    final frame = Rect.fromCenter(
      center: center,
      width: size * .78,
      height: size * .78,
    );
    final stroke = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = size * .07
      ..strokeCap = StrokeCap.round
      ..strokeJoin = StrokeJoin.round
      ..color = ink;
    canvas.drawRRect(
      RRect.fromRectAndRadius(frame, Radius.circular(size * .1)),
      stroke,
    );
    final mountain = Path()
      ..moveTo(frame.left + frame.width * .14, frame.bottom - frame.height * .2)
      ..lineTo(frame.left + frame.width * .42, frame.top + frame.height * .42)
      ..lineTo(
        frame.right - frame.width * .14,
        frame.bottom - frame.height * .2,
      );
    canvas.drawPath(mountain, stroke);
    canvas.drawCircle(
      Offset(frame.right - frame.width * .28, frame.top + frame.height * .3),
      size * .075,
      Paint()..color = ink,
    );
    if (alpha < 1) {
      canvas.restore();
    }
    canvas.restore();
  }

  void _paintShopPhoto(
    Canvas canvas,
    Offset center,
    double width, {
    required double tilt,
    required double depth,
    required double frameAlpha,
    required double translateT,
    required double highlightT,
    String? caption,
  }) {
    final height = width * .85;
    canvas
      ..save()
      ..translate(center.dx, center.dy)
      ..rotate(tilt);
    final card = Rect.fromCenter(
      center: Offset.zero,
      width: width,
      height: height,
    );
    if (frameAlpha > 0) {
      final shape = RRect.fromRectAndRadius(card, const Radius.circular(14));
      if (depth > 0) {
        canvas.drawRRect(
          shape.shift(Offset(0, depth)),
          Paint()
            ..color = tones.edge.withValues(alpha: tones.edge.a * frameAlpha),
        );
      }
      canvas.drawRRect(
        shape,
        Paint()
          ..color = tones.panel.withValues(alpha: tones.panel.a * frameAlpha),
      );
    }
    final pad = width * .044;
    final bottomPad = width * .14;
    final pic = Rect.fromLTRB(
      card.left + pad,
      card.top + pad,
      card.right - pad,
      card.bottom - bottomPad,
    );
    canvas
      ..save()
      ..clipRRect(RRect.fromRectAndRadius(pic, const Radius.circular(8)))
      ..translate(pic.left, pic.top)
      ..scale(pic.width / 288, pic.height / 212);
    ShopPainter(tones).paint(canvas, const Size(288, 212));
    canvas.restore();

    final signRect = Rect.fromCenter(
      center: Offset(0, pic.top + pic.height * .26),
      width: pic.width * .72,
      height: pic.height * .22,
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(signRect, const Radius.circular(8)),
      Paint()..color = tones.panel,
    );
    canvas
      ..save()
      ..clipRRect(RRect.fromRectAndRadius(signRect, const Radius.circular(8)));
    final signSize = signRect.height * .52;
    if (translateT < 1) {
      final y = signRect.center.dy + signRect.height * .6 * translateT;
      _paintText(
        canvas,
        sample.original,
        Offset(signRect.center.dx, y),
        signSize,
        tones.on.withValues(alpha: 1 - translateT),
        maxWidth: signRect.width - 18,
        locale: sample.originalLocale,
      );
    }
    if (translateT > 0) {
      if (highlightT > 0) {
        final markW = (signRect.width - 28) * highlightT;
        canvas.drawRRect(
          RRect.fromRectAndRadius(
            Rect.fromLTWH(
              signRect.left + 14,
              signRect.center.dy + signRect.height * .02,
              markW,
              signRect.height * .32,
            ),
            const Radius.circular(6),
          ),
          Paint()..color = tones.stroke,
        );
      }
      final y = signRect.center.dy - signRect.height * .6 * (1 - translateT);
      _paintText(
        canvas,
        sample.translated,
        Offset(signRect.center.dx, y),
        signSize,
        tones.on.withValues(alpha: translateT),
        maxWidth: signRect.width - 18,
        locale: sample.translatedLocale,
      );
    }
    canvas.restore();
    if (caption != null && frameAlpha > 0) {
      _paintPill(
        canvas,
        Offset(0, (pic.bottom + card.bottom) / 2),
        width * .56,
        24,
        caption,
        fill: tones.tonal.withValues(alpha: tones.tonal.a * frameAlpha),
        ink: tones.label.withValues(alpha: tones.label.a * frameAlpha),
        border: tones.line.withValues(alpha: tones.line.a * frameAlpha),
        fontSize: 13,
      );
    }
    canvas.restore();
  }

  void _paintScene1(Canvas canvas, Size size, double t) {
    final press = during(t, .12, .26, Curve$.cubic);
    final vrIn = during(t, .24, .24, Curve$.back);
    final connIn = during(t, .40, .24, Curve$.back);
    final capIn = during(t, .56, .24, Curve$.back);

    final tileDepth = 12 * (1 - press * .62);
    final tileLift = 12 * press * .62;
    final tileRect = Rect.fromLTWH(82, 114 + tileLift, 146, 214);
    final tileFace = Color.lerp(tones.tonal, tones.active, press)!;
    final tileEdge = Color.lerp(tones.edge, tones.activeEdge, press)!;
    final tileInk = Color.lerp(tones.label, tones.onActive, press)!;
    _paintSlab(
      canvas,
      tileRect,
      radius: 16,
      depth: tileDepth,
      face: tileFace,
      edge: tileEdge,
    );
    _paintGlyph(
      canvas,
      Icons$.photo,
      Offset(tileRect.center.dx, tileRect.top + 86),
      64,
      tileInk,
    );
    _paintText(
      canvas,
      'PHOTO',
      Offset(tileRect.center.dx, tileRect.top + 154),
      26,
      tileInk,
      maxWidth: 126,
      locale: 'en',
    );
    if (press > .5) {
      final checkScale = during(t, .30, .18, Curve$.back);
      _paintCheck(
        canvas,
        Offset(tileRect.right - 8, tileRect.top + 8),
        18 * checkScale,
        tones.panel,
        tones.primary,
      );
    }

    final dotPaint = Paint()..color = tones.primary.withValues(alpha: .45);
    for (var i = 0; i < 4; i++) {
      final dotT = during(t, .26 + i * .06, .12, Curve$.out);
      if (dotT > 0) {
        canvas.drawCircle(Offset(254 + i * 16, 224), 4.5 * dotT, dotPaint);
      }
    }

    void drawCard(
      double progress,
      Rect rect,
      VoidCallback content, {
      Color? face,
      Color? edge,
    }) {
      if (progress <= 0) {
        return;
      }
      canvas
        ..save()
        ..translate(0, 26 * (1 - progress));
      if (progress < 1) {
        canvas.saveLayer(
          rect.inflate(32),
          Paint()..color = Color.fromRGBO(0, 0, 0, progress.clamp(0, 1)),
        );
      }
      _paintSlab(
        canvas,
        rect,
        radius: 16,
        depth: 8,
        face: face ?? tones.panel,
        edge: edge ?? tones.edge,
      );
      content();
      if (progress < 1) {
        canvas.restore();
      }
      canvas.restore();
    }

    final vrRect = const Rect.fromLTWH(332, 74, 256, 86);
    drawCard(vrIn, vrRect, () {
      _paintDrawn(
        canvas,
        Drawn.headset,
        Offset(vrRect.left + 44, vrRect.center.dy),
        40,
        tones.primary,
      );
      _paintText(
        canvas,
        'SteamVR',
        Offset(vrRect.left + 78, vrRect.center.dy),
        26,
        tones.on,
        maxWidth: 130,
        locale: 'en',
        centerAlign: false,
      );
      _paintCheck(
        canvas,
        Offset(vrRect.right - 30, vrRect.center.dy),
        14,
        tones.primary,
        tones.onPrimary,
      );
    });

    final connRect = const Rect.fromLTWH(332, 182, 256, 86);
    drawCard(connIn, connRect, () {
      _paintGlyph(
        canvas,
        Icons$.bolt,
        Offset(connRect.left + 44, connRect.center.dy),
        34,
        tones.primary,
      );
      _paintText(
        canvas,
        text('settings.photo.guide.art.ready'),
        Offset(connRect.left + 76, connRect.center.dy),
        23,
        tones.on,
        maxWidth: 132,
        centerAlign: false,
      );
      _paintCheck(
        canvas,
        Offset(connRect.right - 30, connRect.center.dy),
        14,
        tones.primary,
        tones.onPrimary,
      );
    });

    final capRect = const Rect.fromLTWH(332, 290, 256, 76);
    drawCard(
      capIn,
      capRect,
      () {
        _paintGlyph(
          canvas,
          Icons$.captions,
          Offset(capRect.left + 42, capRect.center.dy),
          30,
          tones.label,
        );
        _paintText(
          canvas,
          text('settings.photo.guide.art.captions_optional'),
          Offset(capRect.left + 72, capRect.center.dy),
          19,
          tones.label,
          maxWidth: 170,
          centerAlign: false,
        );
      },
      face: tones.tonal,
      edge: tones.edge,
    );
  }

  void _paintScene2(Canvas canvas, Size size, double t) {
    final enter = during(t, .0, .20, Curve$.back);
    final finderIn = during(t, .12, .22, Curve$.cubic);
    final snapped = t >= .46;
    final flash = t < .44
        ? 0.0
        : t < .50
        ? during(t, .44, .06, Curve$.out)
        : 1 - during(t, .50, .18, Curve$.out);
    final tilt = during(t, .46, .22, Curve$.back) * (-5 * math.pi / 180);
    final shift = during(t, .56, .26, Curve$.cubic);
    final folderIn = during(t, .58, .24, Curve$.back);

    final photoCenter = Offset(332 - 96 * shift, 218 + 26 * (1 - enter));
    _paintShopPhoto(
      canvas,
      photoCenter,
      286 - 34 * shift,
      tilt: tilt,
      depth: snapped ? 10 : 0,
      frameAlpha: snapped ? 1 : 0,
      translateT: 0,
      highlightT: 0,
    );

    if (!snapped && finderIn > 0) {
      final scale = 1.24 - .24 * finderIn;
      final finderRect = Rect.fromCenter(
        center: photoCenter,
        width: 318 * scale,
        height: 254 * scale,
      );
      final paint = Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 7
        ..strokeCap = StrokeCap.round
        ..color = tones.primary.withValues(alpha: finderIn);
      final corner = Path()
        ..moveTo(0, 42)
        ..lineTo(0, 14)
        ..arcToPoint(const Offset(14, 0), radius: const Radius.circular(14))
        ..lineTo(42, 0);
      for (final (x, y) in const [(0, 0), (1, 0), (0, 1), (1, 1)]) {
        canvas
          ..save()
          ..translate(
            x == 0 ? finderRect.left : finderRect.right,
            y == 0 ? finderRect.top : finderRect.bottom,
          )
          ..scale(x == 0 ? 1 : -1, y == 0 ? 1 : -1)
          ..drawPath(corner, paint)
          ..restore();
      }
      _paintPill(
        canvas,
        Offset(finderRect.left + 64, finderRect.top - 22),
        120,
        34,
        'VRChat',
        fill: tones.primary.withValues(alpha: finderIn),
        ink: tones.onPrimary.withValues(alpha: finderIn),
        fontSize: 16,
      );
    }

    if (folderIn > 0) {
      final folderAlpha = folderIn.clamp(0.0, 1.0);
      final arrowStart = Offset(382, 224);
      final arrowEnd = Offset(440, 224);
      final arrowNow = Offset.lerp(arrowStart, arrowEnd, folderIn)!;
      final arrowPaint = Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 5
        ..strokeCap = StrokeCap.round
        ..color = tones.primary.withValues(alpha: folderAlpha);
      canvas.drawLine(arrowStart, arrowNow, arrowPaint);
      if (folderIn > .5) {
        final head = Path()
          ..moveTo(arrowNow.dx - 11, arrowNow.dy - 9)
          ..lineTo(arrowNow.dx, arrowNow.dy)
          ..lineTo(arrowNow.dx - 11, arrowNow.dy + 9);
        canvas.drawPath(head, arrowPaint);
      }

      final folderRect = Rect.fromCenter(
        center: Offset(536, 224 + 20 * (1 - folderIn)),
        width: 176,
        height: 158,
      );
      _paintSlab(
        canvas,
        folderRect,
        radius: 16,
        depth: 10,
        face: tones.panel,
        edge: tones.edge,
      );
      _paintDrawn(
        canvas,
        Drawn.folder,
        Offset(folderRect.center.dx, folderRect.top + 56),
        58,
        tones.primary,
      );
      _paintText(
        canvas,
        text('settings.photo.guide.art.folder'),
        Offset(folderRect.center.dx, folderRect.bottom - 38),
        17,
        tones.on,
        maxWidth: 156,
      );
      paintRings(
        canvas,
        Offset(folderRect.center.dx, folderRect.top + 56),
        34,
        tones.primary,
        (t - .68) * 3.2,
        level: 2,
        reach: 1.5,
        width: 5,
      );
    }

    if (flash > 0) {
      canvas.drawRect(
        Offset.zero & size,
        Paint()..color = Color.fromRGBO(255, 255, 255, flash * .88),
      );
    }
  }

  void _paintScene3(Canvas canvas, Size size, double t) {
    final ink = GestureInk.onSurface(tones);
    final iconIn = .75 + .25 * during(t, .0, .18, Curve$.back);
    final approach = during(t, .16, .22, Curve$.cubic);
    final squeeze = during(t, .38, .12, Curve$.out);
    final pull = during(t, .50, .34, Curve$.cubic);

    final timerFill = (1 - t * .65).clamp(0.2, 1.0);
    final timerRect = const Rect.fromLTWH(26, 24, 152, 44);
    canvas.drawRRect(
      RRect.fromRectAndRadius(timerRect, const Radius.circular(22)),
      Paint()..color = tones.panel,
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(timerRect, const Radius.circular(22)),
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.5
        ..color = tones.primary,
    );
    canvas.drawArc(
      Rect.fromCircle(
        center: Offset(timerRect.left + 24, timerRect.center.dy),
        radius: 11,
      ),
      -math.pi / 2,
      math.pi * 2 * timerFill,
      false,
      Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 4
        ..strokeCap = StrokeCap.round
        ..color = tones.primary,
    );
    _paintText(
      canvas,
      text('settings.photo.guide.art.window_10s'),
      Offset(timerRect.center.dx + 14, timerRect.center.dy),
      18,
      tones.primary,
      maxWidth: 102,
    );

    final gazeCenter = const Offset(468, 52);
    _paintDrawn(
      canvas,
      Drawn.headset,
      gazeCenter,
      40,
      tones.on.withValues(alpha: .72),
    );
    final rayPaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3
      ..strokeCap = StrokeCap.round
      ..color = tones.primary.withValues(alpha: .35 * iconIn.clamp(0.0, 1.0));
    for (var i = 0; i < 3; i++) {
      final a = Offset.lerp(
        const Offset(468, 82),
        const Offset(468, 134),
        i / 3,
      )!;
      final b = Offset.lerp(
        const Offset(468, 82),
        const Offset(468, 134),
        (i + .55) / 3,
      )!;
      canvas.drawLine(a, b, rayPaint);
    }

    final armPath = Path()
      ..moveTo(664, 344)
      ..quadraticBezierTo(568, 300, 492, 246)
      ..quadraticBezierTo(470, 232, 456, 252)
      ..quadraticBezierTo(442, 274, 464, 294)
      ..quadraticBezierTo(540, 356, 664, 412)
      ..close();
    canvas.drawPath(armPath, Paint()..color = tones.skin);
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        const Rect.fromLTWH(474, 242, 16, 48),
        const Radius.circular(8),
      ),
      Paint()..color = tones.primary.withValues(alpha: .55),
    );
    paintPad(
      canvas,
      const Offset(454, 272),
      .48,
      ink,
      const PadPose.rest(),
      right: true,
    );
    _paintPill(
      canvas,
      const Offset(522, 398),
      194,
      38,
      text('settings.photo.guide.art.right_wrist'),
      fill: tones.panel,
      ink: tones.on,
      border: tones.edge,
      fontSize: 17,
    );

    final wristIconHome = const Offset(468, 178);
    final leftStart = const Offset(196, 246);
    final leftGrab = const Offset(374, 206);
    final leftPulled = const Offset(188, 232);
    final leftPos = pull > 0
        ? Offset.lerp(leftGrab, leftPulled, pull)!
        : Offset.lerp(leftStart, leftGrab, approach)!;
    final iconPos = pull > 0
        ? Offset.lerp(wristIconHome, leftPulled + const Offset(72, -32), pull)!
        : wristIconHome;
    final near = approach > .75;

    if (pull > .05) {
      final arrowPaint = Paint()
        ..style = PaintingStyle.stroke
        ..strokeWidth = 6
        ..strokeCap = StrokeCap.round
        ..strokeJoin = StrokeJoin.round
        ..color = tones.primary;
      final startX = 434.0;
      final endX = startX - 172 * pull;
      final curve = Path()
        ..moveTo(startX, 142)
        ..quadraticBezierTo((startX + endX) / 2, 104, endX, 140);
      canvas.drawPath(curve, arrowPaint);
      final head = Path()
        ..moveTo(endX + 14, 128)
        ..lineTo(endX, 140)
        ..lineTo(endX + 16, 150);
      canvas.drawPath(head, arrowPaint);
    }

    if (pull > .28) {
      final bloom = ((pull - .28) / .72).clamp(0.0, 1.0);
      canvas
        ..save()
        ..translate(leftPos.dx + 146, leftPos.dy - 12)
        ..scale(.35 + .65 * bloom);
      _paintShopPhoto(
        canvas,
        Offset.zero,
        136,
        tilt: -0.05,
        depth: 6,
        frameAlpha: bloom,
        translateT: 0,
        highlightT: 0,
      );
      canvas.restore();
    }

    _paintWristIcon(
      canvas,
      iconPos,
      54 * iconIn,
      glowing: near || squeeze > 0,
      alpha: (iconIn.clamp(0.0, 1.0) * (1 - pull * 1.35)).clamp(0.0, 1.0),
    );

    if (squeeze > .1) {
      paintRings(
        canvas,
        leftPos + const Offset(-42, 12),
        30,
        tones.primary,
        (t - .38) * 3.4,
        level: 2,
        reach: 1.7,
        width: 5,
      );
    }

    paintPad(
      canvas,
      leftPos,
      .84,
      ink,
      PadPose(trigger: 0, grip: squeeze),
      right: false,
    );

    final gripTip = leftPos + const Offset(-46, 10);
    final gripPill = Offset(math.max(82, leftPos.dx - 128), leftPos.dy + 30);
    final badgeAlpha = .76 + .24 * math.max(approach, squeeze);
    canvas.drawLine(
      gripPill + const Offset(54, -10),
      gripTip,
      Paint()
        ..strokeWidth = 3
        ..strokeCap = StrokeCap.round
        ..color = tones.primary.withValues(alpha: badgeAlpha),
    );
    _paintPill(
      canvas,
      gripPill,
      126,
      36,
      text('settings.photo.guide.art.grip'),
      fill: Color.lerp(
        tones.panel,
        tones.primary,
        squeeze,
      )!.withValues(alpha: badgeAlpha),
      ink: Color.lerp(
        tones.primary,
        tones.onPrimary,
        squeeze,
      )!.withValues(alpha: badgeAlpha),
      border: tones.primary.withValues(alpha: badgeAlpha),
      fontSize: 16,
    );

    _paintPill(
      canvas,
      Offset(math.max(92, leftPos.dx - 16), leftPos.dy - 98),
      128,
      32,
      text('settings.photo.guide.art.trigger_not'),
      fill: tones.tonal,
      ink: tones.label,
      border: tones.line,
      fontSize: 14,
    );

    _paintPill(
      canvas,
      const Offset(164, 398),
      188,
      38,
      text('settings.photo.guide.art.left_hand'),
      fill: tones.panel,
      ink: tones.primary,
      border: tones.primary,
      fontSize: 17,
    );
  }

  void _paintScene4(Canvas canvas, Size size, double t) {
    final enter = during(t, .0, .20, Curve$.back);
    final trans = during(t, .18, .28, Curve$.cubic);
    final mark = during(t, .36, .24, Curve$.cubic);
    final langIn = during(t, .44, .22, Curve$.back);
    final reopenIn = during(t, .60, .22, Curve$.back);

    final ink = GestureInk.onSurface(tones);
    paintPad(
      canvas,
      Offset(92, 336 + 20 * (1 - enter)),
      .56,
      ink,
      const PadPose(trigger: 0, grip: .85),
      right: false,
    );
    _paintShopPhoto(
      canvas,
      Offset(244, 198 + 24 * (1 - enter)),
      292,
      tilt: -3.5 * math.pi / 180,
      depth: 12,
      frameAlpha: 1,
      translateT: trans,
      highlightT: mark,
      caption: text('settings.photo.guide.art.demo'),
    );

    if (langIn > 0) {
      final card = Rect.fromLTWH(422, 108 + 20 * (1 - langIn), 214, 96);
      canvas.save();
      if (langIn < 1) {
        canvas.saveLayer(
          card.inflate(24),
          Paint()..color = Color.fromRGBO(0, 0, 0, langIn.clamp(0, 1)),
        );
      }
      _paintSlab(
        canvas,
        card,
        radius: 16,
        depth: 8,
        face: tones.panel,
        edge: tones.edge,
      );
      _paintGlyph(
        canvas,
        Icons$.translate,
        Offset(card.left + 32, card.top + 32),
        26,
        tones.primary,
      );
      _paintText(
        canvas,
        text('settings.photo.guide.art.self_lang'),
        Offset(card.left + 54, card.top + 32),
        17,
        tones.label,
        maxWidth: 146,
        centerAlign: false,
      );
      _paintText(
        canvas,
        selfLanguage,
        Offset(card.center.dx, card.bottom - 28),
        24,
        tones.on,
        maxWidth: 184,
      );
      if (langIn < 1) {
        canvas.restore();
      }
      canvas.restore();
    }

    if (reopenIn > 0) {
      final card = Rect.fromLTWH(422, 232 + 20 * (1 - reopenIn), 214, 96);
      canvas.save();
      if (reopenIn < 1) {
        canvas.saveLayer(
          card.inflate(24),
          Paint()..color = Color.fromRGBO(0, 0, 0, reopenIn.clamp(0, 1)),
        );
      }
      _paintSlab(
        canvas,
        card,
        radius: 16,
        depth: 8,
        face: tones.tonal,
        edge: tones.edge,
      );
      _paintGlyph(
        canvas,
        Icons$.replay,
        Offset(card.left + 34, card.center.dy),
        30,
        tones.primary,
      );
      _paintText(
        canvas,
        text('settings.photo.guide.art.reopen_10m'),
        Offset(card.left + 58, card.center.dy),
        20,
        tones.on,
        maxWidth: 142,
        centerAlign: false,
      );
      if (reopenIn < 1) {
        canvas.restore();
      }
      canvas.restore();
    }
  }

  @override
  void paint(Canvas canvas, Size size) {
    final total = clock.value * photoGuideSceneCount;
    final scene = total.floor().clamp(0, photoGuideSceneCount - 1);
    final local = (total - scene).clamp(0.0, 1.0);
    canvas
      ..save()
      ..clipRect(Offset.zero & size);
    switch (scene) {
      case 0:
        _paintScene1(canvas, size, local);
      case 1:
        _paintScene2(canvas, size, local);
      case 2:
        _paintScene3(canvas, size, local);
      default:
        _paintScene4(canvas, size, local);
    }
    canvas.restore();
  }

  @override
  bool shouldRepaint(PhotoGuideStagePainter old) =>
      old.tones != tones ||
      old.text != text ||
      old.selfCode != selfCode ||
      old.selfLanguage != selfLanguage;
}
