import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../app/stage.dart';
import '../core/catalog.dart';
import '../core/protocol.dart';
import '../covers/engine_cover.dart';
import '../covers/keys_cover.dart';
import '../covers/models_cover.dart';
import '../covers/options_cover.dart';
import '../covers/server_cover.dart';
import '../covers/text_cover.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/reverted.dart';
import '../ui/tokens.dart';
import 'setting_card.dart';

class TranslationScreen extends StatelessWidget {
  const TranslationScreen({super.key});

  static const _connection = 'translation.connection';
  static const _extension = 'translation.http_extension_id';

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    return ListenableBuilder(
      listenable: Listenable.merge([
        app.live,
        app.nav,
        app.core.dashboard,
        app.core.models,
        app.core.credentials,
      ]),
      builder: (context, _) {
        final text = app.text;
        final surface = Tones.of(context).surface;
        final dashboard = app.core.dashboard.value;
        PanelSpec card(int index, Widget child) => PanelSpec(
          id: 'engine$index',
          page: 0,
          box: Rect.fromLTWH(index * 373.3, 0, 357.3, 625),
          color: surface,
          child: child,
        );
        PanelSpec narrow(int index, Widget child) => PanelSpec(
          id: 'more$index',
          page: 1,
          box: Rect.fromLTWH(index * 280, 0, 264, 689),
          color: surface,
          child: child,
        );
        final connecting = app.nav.fold == 'connection';
        final hints = app.core.rule('vocabulary.terms');
        final saved = [
          for (final MapEntry(:key, :value) in keyNames.entries)
            if (app.core.credential(key)?.present ?? false) value,
          if (hasQwen(app)) 'Qwen',
        ];
        final installed = (app.core.models.value?.entries ?? const [])
            .where((model) => model.status == 'installed')
            .length;
        return Board(
          panels: [
            card(
              0,
              SettingCard(
                title: text('settings.section.stt'),
                picture: const Glyph(Icons$.mic, size: 190),
                lit: dashboard?.talk.on ?? false,
                keys: [
                  _engine(app, 'recognition.self'),
                  Reverted(
                    fields: const {'vocabulary.terms'},
                    child: KeyCap(
                      text('settings.section.custom_vocabulary'),
                      size: KeySize.sub,
                      enabled: hints?.applies ?? true,
                      onBlocked: () => hints?.reason == null
                          ? null
                          : app.tell(hints!.reason!),
                      onTap: () => app.nav.open(TextCover(Writing.hints)),
                    ),
                  ),
                ],
              ),
            ),
            card(
              1,
              SettingCard(
                title: text('settings.section.peer_stt'),
                picture: const Glyph(Icons$.headset, size: 190),
                lit: dashboard?.listen.on ?? false,
                keys: [
                  _engine(app, 'recognition.peer'),
                  const ToggleKey(
                    'stt.speaker_diarization',
                    'settings.speaker_diarization',
                    size: KeySize.sub,
                  ),
                ],
              ),
            ),
            card(
              2,
              SettingCard(
                title: text('settings.section.translation'),
                picture: const Glyph(Icons$.translate, size: 190),
                lit: dashboard?.translation.on ?? false,
                open: connecting,
                keys: connecting
                    ? optionKeys(context, _connection, noteLines: 2)
                    : [_engine(app, 'translation.selection'), _route(app)],
              ),
            ),
            narrow(
              0,
              SettingCard(
                title: text('settings.model_assets'),
                picture: const DrawnIcon(Drawn.store, size: 150),
                narrow: true,
                keys: [
                  KeyCap(
                    '$installed',
                    size: KeySize.narrow,
                    note: text('model_assets.installed_count'),
                    onTap: () => app.nav.open(ModelsCover()),
                  ),
                ],
              ),
            ),
            narrow(
              1,
              SettingCard(
                title: text('settings.section.api_keys'),
                picture: const DrawnIcon(Drawn.key, size: 170),
                narrow: true,
                keys: [
                  KeyCap(
                    '${saved.length}',
                    size: KeySize.narrow,
                    note: saved.join(', '),
                    noteLines: 2,
                    onTap: () => app.nav.open(KeysCover()),
                  ),
                ],
              ),
            ),
            narrow(
              2,
              SettingCard(
                title: text('settings.section.persona'),
                picture: const DrawnIcon(Drawn.bubble, size: 150),
                narrow: true,
                keys: [
                  Reverted(
                    fields: const {'prompt.text'},
                    child: KeyCap(
                      text('presets.edit'),
                      size: KeySize.narrow,
                      onTap: () => app.nav.open(TextCover(Writing.prompt)),
                    ),
                  ),
                ],
              ),
            ),
            narrow(
              3,
              SettingCard(
                title: 'GPU',
                picture: const DrawnIcon(Drawn.chip, size: 160),
                narrow: true,
                keys: [
                  _gpu(app, 'stt.gpu_device_id', 'settings.gpu_device.asr'),
                  _gpu(
                    app,
                    'translation.gpu_device_id',
                    'settings.gpu_device.llm',
                  ),
                ],
              ),
            ),
          ],
        );
      },
    );
  }

  Widget _engine(AppModel app, String field) {
    final option = app.core.chosen(field);
    final (name, note) = option == null
        ? ('', '')
        : splitNote(app.text.option(option));
    final (words, build) = _modelBuild(name);
    return Reverted(
      fields: {field},
      child: KeyCap(
        words,
        size: KeySize.value,
        note: note.isEmpty ? build : note,
        onTap: () => app.nav.open(EngineCover(field)),
      ),
    );
  }

  static (String, String) _modelBuild(String name) {
    final match = RegExp(r'^(.*\D) (\d+B A\d+B)$').firstMatch(name);
    return match == null || name.length < 20
        ? (name, '')
        : (match[1]!, match[2]!);
  }

  Widget _route(AppModel app) {
    final options = app.core.rule(_connection)?.options ?? const <Option>[];
    final extensions =
        app.core.settings['translation.selection'] == 'custom_http';
    final chosen = app.core.chosen(extensions ? _extension : _connection);
    final page = switch (app.core.settings['translation.selection']) {
      'local_llm' => () => ServerCover(Server.translation),
      'custom_http' => ExtensionCover.new,
      _ => null,
    };
    final many =
        options.length > 1 && (app.core.rule(_connection)?.applies ?? false);
    return Reverted(
      fields: const {_connection, _extension},
      child: KeyCap(
        chosen != null
            ? app.text.option(chosen)
            : extensions
            ? app.text('settings.http_extension.none')
            : '',
        size: KeySize.sub,
        tone: many || page != null ? KeyTone.normal : KeyTone.still,
        onTap: page != null
            ? () => app.nav.open(page())
            : () => app.nav.setFold('connection'),
      ),
    );
  }

  Widget _gpu(AppModel app, String field, String label) {
    final rule = app.core.rule(field);
    final chosen = app.core.chosen(field);
    return Reverted(
      fields: {field},
      child: KeyCap(
        chosen == null
            ? app.text('settings.gpu_device.auto')
            : app.text.option(chosen),
        size: KeySize.narrow,
        note: app.text(label),
        enabled: rule?.applies ?? false,
        onBlocked: () => rule?.reason == null ? null : app.tell(rule!.reason!),
        onTap: () {
          unawaited(app.run(const GpuDiscoverCommand()));
          app.nav.open(OptionsCover(field, label));
        },
      ),
    );
  }
}
