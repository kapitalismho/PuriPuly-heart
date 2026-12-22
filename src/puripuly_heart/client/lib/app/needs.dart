import 'dart:async';
import 'dart:ui';

import '../core/protocol.dart';
import '../covers/consent_cover.dart';
import '../covers/keys_cover.dart';
import '../covers/link_cover.dart';
import '../covers/models_cover.dart';
import '../covers/server_cover.dart';
import '../covers/sign_in_cover.dart';
import '../covers/text_cover.dart';
import '../ui/press.dart';
import 'model.dart';
import 'nav.dart';

bool openNeed(
  AppModel app,
  Need need, {
  VoidCallback? then,
  VoidCallback? useLocal,
  bool translate = false,
  bool warn = false,
  int? slot,
  PressOrigin? origin,
}) {
  final CoverPage? page = switch (need.kind) {
    NeedKind.credential => coverForKey(
      app,
      need.id,
      warn: warn,
      then: then,
      useLocal: useLocal,
    ),
    NeedKind.account when need.id == 'chatgpt' => SignInCover(
      Provider.chatgpt,
      then: translate ? null : then,
      translate: translate,
    ),
    NeedKind.account => SignInCover.managed(
      app,
      then: translate ? null : then,
      translate: translate,
    ),
    NeedKind.model => ModelsCover(model: need.id),
    NeedKind.server => ServerCover(switch (need.id) {
      'custom_stt' => Server.recognition,
      'photo' => Server.photo,
      _ => Server.translation,
    }, slot: slot),
    NeedKind.extension => ExtensionCover(slot: slot),
    NeedKind.setting when need.id == 'translation.http_extension_id' =>
      ExtensionCover(slot: slot),
    NeedKind.consent when need.id == 'peer_translation' =>
      ConsentCover.listening(then ?? () {}),
    NeedKind.consent when need.id == 'direct_link' => LinkNotice(
      () =>
          unawaited(app.run(const DirectLinkStartCommand(acceptNotice: true))),
    ),
    _ => null,
  };
  if (page == null) {
    if (need.kind == NeedKind.setting) {
      app.nav.go(switch (need.id.split('.').first) {
        'audio' => Place.audio,
        'photo' => Place.photo,
        'overlay' => Place.overlay,
        _ => Place.translation,
      });
    }
    return false;
  }
  app.nav.open(page, origin: origin);
  return true;
}

void openSection(AppModel app, String section, String? provider) {
  switch (section) {
    case 'api':
      app.nav.go(Place.translation);
      final id = provider == null ? null : credentialFor(app, provider);
      if (id != null) {
        app.nav.open(coverForKey(app, id));
      } else if (provider == 'chatgpt') {
        app.nav.open(SignInCover(Provider.chatgpt));
      } else {
        app.nav.open(KeysCover());
      }
    case 'photo':
      app.nav.go(Place.photo);
    case 'overlay':
      app.nav.go(Place.overlay);
    case 'prompts':
      app.nav.go(Place.translation);
      app.nav.open(TextCover(Writing.prompt));
    default:
      app.nav.go(Place.general);
  }
}

String? credentialFor(AppModel app, String provider) => app
    .core
    .credentials
    .value
    ?.entries
    .where((entry) => entry.provider == provider || entry.id == provider)
    .firstOrNull
    ?.id;
