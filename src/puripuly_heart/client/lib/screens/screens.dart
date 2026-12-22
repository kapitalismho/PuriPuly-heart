import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../app/nav.dart';
import '../ui/fit_text.dart';
import '../ui/kit.dart';
import '../ui/tokens.dart';
import 'about.dart';
import 'audio.dart';
import 'chat.dart';
import 'dashboard.dart';
import 'general.dart';
import 'hub.dart';
import 'link.dart';
import 'overlay.dart';
import 'photo.dart';
import 'presets.dart';
import 'translation.dart';
import 'voice.dart';

Widget buildScreen(BuildContext context, Place place) => place.inSettings
    ? _WhenLoaded(builder: (context) => _screen(place))
    : _screen(place);

class _WhenLoaded extends StatelessWidget {
  const _WhenLoaded({required this.builder});

  final WidgetBuilder builder;

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    return ListenableBuilder(
      listenable: Listenable.merge([app.core.settings, app.core.choices]),
      builder: (context, _) =>
          app.core.settings.loaded && app.core.choices.value != null
          ? builder(context)
          : Center(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  const Ring(),
                  const SizedBox(height: 24),
                  FitText(
                    app.text('core.starting'),
                    size: 32,
                    color: Tones.of(context).label,
                  ),
                ],
              ),
            ),
    );
  }
}

Widget _screen(Place place) => switch (place) {
  Place.dash => const DashboardScreen(),
  Place.chat => const ChatScreen(),
  Place.translation => const TranslationScreen(),
  Place.photo => const PhotoScreen(),
  Place.overlay => const OverlayScreen(),
  Place.general => const GeneralScreen(),
  Place.audio => const AudioScreen(),
  Place.presets => const PresetsScreen(),
  Place.about => const AboutScreen(),
  Place.voice => const VoiceScreen(),
  Place.link => const LinkScreen(),
  Place.hub => const HubScreen(),
};
