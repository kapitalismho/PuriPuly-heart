import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../app/nav.dart';
import '../app/stage.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/slab.dart';

const hubPlaces = [
  (Place.translation, 'settings.subtab.api', Icons$.hubTranslation),
  (Place.photo, 'settings.subtab.photo', Icons$.hubPhoto),
  (Place.overlay, 'settings.subtab.overlay', Icons$.hubOverlay),
  (Place.general, 'settings.subtab.general', Icons$.hubGeneral),
  (Place.audio, 'settings.subtab.audio', Icons$.hubAudio),
  (Place.presets, 'settings.subtab.presets', Icons$.hubPresets),
  (Place.voice, 'settings.subtab.voice', Icons$.hubVoice),
  (Place.link, 'settings.subtab.sharing', Icons$.link),
];

class HubScreen extends StatelessWidget {
  const HubScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    return Board(
      panels: [
        for (final (index, (place, label, icon)) in hubPlaces.indexed)
          PanelSpec(
            id: place.name,
            box: Rect.fromLTWH(
              index % 3 * 373.3,
              index ~/ 3 * 235,
              357.3,
              203,
            ),
            child: Slab(
              kind: tileKind(context),
              label: app.text(label),
              onTap: () => app.nav.go(place),
              child: TileFace(
                icon: Glyph(icon, size: 80),
                label: app.text(label),
                size: 34,
              ),
            ),
          ),
      ],
    );
  }
}
