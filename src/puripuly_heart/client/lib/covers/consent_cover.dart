import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../app/nav.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/fonts.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';

final class ConsentCover extends CoverPage {
  ConsentCover({
    required this.name,
    required this.body,
    required this.accept,
    required this.cancel,
    required this.then,
    this.pictures = const (Icons$.headset, Drawn.hand, Drawn.shield),
  });

  factory ConsentCover.listening(VoidCallback then) => ConsentCover(
    name: 'consent:listening',
    body: 'peer_translation_eula.body',
    accept: 'peer_translation_eula.accept',
    cancel: 'peer_translation_eula.cancel',
    then: then,
  );

  @override
  final String name;
  final String body;
  final String accept;
  final String cancel;
  final VoidCallback then;
  final (IconData, Drawn, Drawn) pictures;

  @override
  bool get once => true;

  @override
  bool get required => true;

  @override
  bool get strip => false;

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    final text = app.text;
    final tones = Tones.of(context);
    final parts = text(body).split('\n\n');
    final (first, second, third) = pictures;
    return Stack(
      children: [
        Positioned(
          left: 16,
          top: 16,
          width: 480,
          height: 818,
          child: _Panel(
            color: tones.active,
            ink: tones.onActive,
            text: parts[0],
            size: 27,
            height: 500,
            picture: Positioned(
              left: 20,
              bottom: 6,
              child: Glyph(
                first,
                size: 270,
                color: tones.onActive.withValues(alpha: .4),
              ),
            ),
          ),
        ),
        for (final (index, (top, height, icon, size, right, bottom))
            in [
              (16.0, 262.0, second, 120.0, 34.0, 30.0),
              (294.0, 342.0, third, 130.0, 28.0, 26.0),
            ].indexed)
          Positioned(
            left: 512,
            top: top,
            width: 608,
            height: height,
            child: _Panel(
              color: tones.surface,
              ink: tones.on,
              text: parts.elementAtOrNull(index + 1) ?? '',
              size: 25,
              height: height - 58,
              right: 190,
              picture: Positioned(
                right: right,
                bottom: bottom,
                child: DrawnIcon(icon, size: size, color: tones.skin),
              ),
            ),
          ),
        Positioned(
          left: 512,
          width: 608,
          bottom: 27,
          child: Column(
            children: [
              KeyCap(
                text(accept),
                size: KeySize.value,
                tone: KeyTone.hot,
                onTap: () {
                  app.nav.close(page: this, wash: true);
                  then();
                },
              ),
              const SizedBox(height: 26),
              KeyCap(
                text(cancel),
                size: KeySize.sub,
                onTap: () => app.nav.close(page: this),
              ),
            ],
          ),
        ),
      ],
    );
  }
}

class _Panel extends StatelessWidget {
  const _Panel({
    required this.color,
    required this.ink,
    required this.text,
    required this.size,
    required this.height,
    required this.picture,
    this.right = 34,
  });

  final Color color;
  final Color ink;
  final String text;
  final double size;
  final double height;
  final double right;
  final Widget picture;

  @override
  Widget build(BuildContext context) {
    final cut = text.indexOf('\n');
    final title = cut < 0 ? text : text.substring(0, cut);
    final rest = cut < 0 ? '' : text.substring(cut + 1);
    final style = DefaultTextStyle.of(context).style.copyWith(color: ink);
    return Enter(
      kind: EnterKind.item,
      child: ClipRRect(
        borderRadius: BorderRadius.circular(panelRadius),
        child: ColoredBox(
          color: color,
          child: Stack(
            fit: StackFit.expand,
            children: [
              picture,
              Positioned(
                left: 34,
                right: right,
                top: 30,
                height: height,
                child: Align(
                  alignment: Alignment.topLeft,
                  child: Ink(
                    color: ink,
                    child: FitText.rich(
                      (size) => TextSpan(
                        children: [
                          TextSpan(
                            text: keepWords(title),
                            style: style.copyWith(
                              fontSize: size * 1.42,
                              height: 1.32,
                            ),
                          ),
                          if (rest.isNotEmpty) ...[
                            TextSpan(
                              text: '\n\n',
                              style: style.copyWith(
                                fontSize: size * .32,
                                height: 1,
                              ),
                            ),
                            TextSpan(
                              text: keepWords(rest),
                              style: style.copyWith(
                                fontSize: size,
                                height: 1.5,
                              ),
                            ),
                          ],
                        ],
                      ),
                      size: size,
                      lines: null,
                    ),
                  ),
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}
