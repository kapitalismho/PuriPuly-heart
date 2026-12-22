import 'package:flutter/widgets.dart';

import '../app/nav.dart';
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

Widget buildScreen(BuildContext context, Place place) => switch (place) {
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
