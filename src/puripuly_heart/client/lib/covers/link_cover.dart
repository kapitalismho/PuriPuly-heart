import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/tokens.dart';
import 'bento.dart';

const speakerColors = [
  Color(0xffffd700),
  Color(0xff40dbff),
  Color(0xffff7f5c),
  Color(0xff7593ff),
];

final class LinkNotice extends CoverPage {
  const LinkNotice(this.onAccept);

  final VoidCallback onAccept;

  @override
  String get name => 'link-notice';

  @override
  bool get once => true;

  @override
  bool get bare => true;

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    final text = app.text;
    final tones = Tones.of(context);
    Widget corner(Widget art) => Positioned(right: 28, bottom: 24, child: art);
    return Bento(
      start: const BentoCell(9, 4, 10, 3),
      later: const BentoCell(6, 3, 10, 3),
      onStart: () {
        app.nav.close(page: this);
        onAccept();
      },
      onLater: () => app.nav.close(page: this),
      tiles: [
        BentoTile(
          const BentoCell(1, 5, 1, 12),
          text: text('direct_link.notice.direct'),
          primary: true,
          size: 72,
          lines: 3,
          art: [
            Positioned(
              left: 0,
              right: 0,
              top: 340,
              child: Center(
                child: Glyph(Icons$.link, size: 320, color: tones.onPrimary),
              ),
            ),
          ],
        ),
        BentoTile(
          const BentoCell(6, 7, 1, 4),
          text: text('direct_link.notice.auto'),
          art: [corner(Glyph(Icons$.room, size: 124, color: tones.label))],
        ),
        BentoTile(
          const BentoCell(6, 3, 5, 5),
          text: text('direct_link.notice.speakers'),
          art: [
            corner(
              Row(
                spacing: 12,
                children: [
                  for (final color in speakerColors.skip(1))
                    DecoratedBox(
                      decoration: BoxDecoration(
                        color: color,
                        shape: BoxShape.circle,
                      ),
                      child: const SizedBox.square(dimension: 56),
                    ),
                ],
              ),
            ),
          ],
        ),
        BentoTile(
          const BentoCell(9, 4, 5, 5),
          text: text('direct_link.notice.faster'),
          art: [corner(Glyph(Icons$.bolt, size: 148, color: tones.label))],
        ),
      ],
    );
  }
}

final class InviteCover extends CoverPage {
  const InviteCover({required this.onCreate, required this.onPaste});

  final VoidCallback onCreate;
  final VoidCallback onPaste;

  @override
  String get name => 'link-invite';

  @override
  bool get once => true;

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    Widget choice(String key, VoidCallback onTap) => KeyCap(
      app.text(key),
      size: KeySize.value,
      onTap: () {
        app.nav.close(page: this);
        onTap();
      },
    );
    return Stack(
      fit: StackFit.expand,
      children: [
        SheetTop.words(app.text('direct_link.invite.title')),
        SheetBody(
          child: Column(
            spacing: 24,
            children: [
              choice('direct_link.invite.create', onCreate),
              choice('direct_link.invite.paste', onPaste),
            ],
          ),
        ),
      ],
    );
  }
}
