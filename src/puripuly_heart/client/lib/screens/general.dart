import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../app/stage.dart';
import '../covers/chatbox_cover.dart';
import '../covers/osc_cover.dart';
import '../ui/fit_text.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/reverted.dart';
import '../ui/tokens.dart';
import 'setting_card.dart';

const localeNames = [
  ('ko', '한국어', '가'),
  ('ja', '日本語', 'あ'),
  ('zh-CN', '中文', '文'),
  ('en', 'English', 'A'),
  ('ru', 'Русский', 'Я'),
];

class _SteamStart extends StatefulWidget {
  const _SteamStart();

  @override
  State<_SteamStart> createState() => _SteamStartState();
}

class _SteamStartState extends State<_SteamStart> {
  @override
  void initState() {
    super.initState();
    context.app.steamStart();
  }

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    return ListenableBuilder(
      listenable: Listenable.merge([app.live, app.autoStart]),
      builder: (context, _) {
        final enabled = app.autoStart.value;
        return SwitchTile(
          label: app.text('steamvr.start'),
          picture: const DrawnIcon(Drawn.headset, size: 116),
          on: enabled == true,
          onTap: enabled == null ? null : () => app.steamStart(!enabled),
        );
      },
    );
  }
}

class GeneralScreen extends StatelessWidget {
  const GeneralScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    return ListenableBuilder(
      listenable: Listenable.merge([app.live, app.nav, app.core.osc]),
      builder: (context, _) {
        final text = app.text;
        final tones = Tones.of(context);
        final settings = app.core.settings;
        final locale = localeNames.firstWhere((item) => item.$1 == text.locale);
        final naming = app.nav.fold == 'locale';
        final osc = app.core.osc.value;
        final connection = settings.map('osc.connection');
        final mode = connection['mode'] as String? ?? 'automatic';
        PanelSpec card(int index, Widget child) => PanelSpec(
          id: 'general$index',
          page: 0,
          box: Rect.fromLTWH(index * 373.3, 0, 357.3, 625),
          color: tones.surface,
          child: child,
        );
        return Board(
          panels: [
            card(
              0,
              SettingCard(
                title: text('settings.section.ui'),
                picture: FitText(locale.$3, size: 230, height: 1),
                open: naming,
                keys: naming
                    ? [
                        for (final (code, name, _) in localeNames)
                          KeyCap(
                            name,
                            on: code == text.locale,
                            onTap: () {
                              app.nav.setFold(null);
                              app.change({'locale': code});
                            },
                          ),
                      ]
                    : [
                        Reverted(
                          fields: const {'locale'},
                          child: KeyCap(
                            locale.$2,
                            size: KeySize.value,
                            onTap: () => app.nav.setFold('locale'),
                          ),
                        ),
                      ],
              ),
            ),
            card(
              1,
              SettingCard(
                title: text('settings.chatbox_include_source'),
                picture: ConstrainedBox(
                  constraints: const BoxConstraints(
                    maxWidth: 300,
                    maxHeight: 270,
                  ),
                  child: Bubble(
                    child: FitText(
                      chatboxSample(
                        app,
                        settings.text('chatbox.source'),
                        settings.text('chatbox.custom_format'),
                      ),
                      size: 32,
                      lines: null,
                      height: 1.35,
                      color: tones.on,
                      align: TextAlign.center,
                    ),
                  ),
                ),
                keys: [
                  Reverted(
                    fields: const {'chatbox.source', 'chatbox.custom_format'},
                    child: KeyCap(
                      text(
                        'settings.chatbox_source.${settings.text('chatbox.source')}',
                      ),
                      size: KeySize.value,
                      onTap: () => app.nav.open(ChatboxCover()),
                    ),
                  ),
                ],
              ),
            ),
            card(
              2,
              SettingCard(
                title: text('settings.osc.connection.title'),
                picture: AnimatedOpacity(
                  duration: Time.hover,
                  opacity: mode == 'off' ? .35 : 1,
                  child: FitText(
                    '${osc?.sendPort ?? connection['send_port']}\n'
                    '${osc?.receivePort ?? connection['receive_port']}',
                    size: 84,
                    lines: 2,
                    height: 1.35,
                  ),
                ),
                keys: [
                  Reverted(
                    fields: const {'osc.connection'},
                    child: KeyCap(
                      text('settings.osc.mode.$mode'),
                      size: KeySize.value,
                      onTap: () => app.nav.open(OscCover()),
                    ),
                  ),
                ],
              ),
            ),
            for (final (index, tile) in const [
              SettingTile(
                'vrc_mic_intercept.enabled',
                'settings.vrc_mic_intercept',
                DrawnIcon(Drawn.mute, size: 116),
              ),
              SettingTile(
                'clipboard.enabled',
                'settings.clipboard_auto_translate',
                DrawnIcon(Drawn.clipboard, size: 116),
              ),
              _SteamStart(),
              SettingTile(
                'chatbox.activation_notice.enabled',
                'settings.activation_notice.title',
                DrawnIcon(Drawn.bell, size: 116),
              ),
              SettingTile(
                'telemetry.enabled',
                'settings.telemetry.title',
                DrawnIcon(Drawn.bars, size: 116),
              ),
            ].indexed)
              PanelSpec(
                id: 'switch$index',
                page: 1,
                box: Rect.fromLTWH(
                  index % 3 * 373.3,
                  index ~/ 3 * 352.5,
                  357.3,
                  320.5,
                ),
                child: tile,
              ),
          ],
        );
      },
    );
  }
}
