import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../core/protocol.dart';
import '../ui/fit_text.dart';
import '../ui/glide.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/tokens.dart';
import 'keys_cover.dart';

enum Server {
  recognition(
    title: 'settings.custom_stt.title',
    address: 'stt.custom.endpoint',
    model: 'stt.custom.model',
    extra: 'stt.custom.extra_json',
    credential: 'custom_stt_api_key',
    labels: 'settings.custom_stt',
    choice: 'stt.custom.realtime_profile',
    choiceTitle: 'settings.custom_stt.realtime_profile',
  ),
  translation(
    title: 'settings.local_llm.connection',
    address: 'local_llm.base_url',
    model: 'local_llm.model',
    extra: 'local_llm.extra_body_json',
    credential: 'local_llm_api_key',
    labels: 'settings.local_llm',
  ),
  photo(
    title: 'settings.photo.route.custom',
    address: 'photo.base_url',
    model: 'photo.model',
    extra: 'photo.extra_body_json',
    credential: 'photo_api_key',
    labels: 'settings.local_llm',
    choice: 'photo.coordinates',
    choiceTitle: 'settings.photo.coordinates.title',
  );

  const Server({
    required this.title,
    required this.address,
    required this.model,
    required this.extra,
    required this.credential,
    required this.labels,
    this.choice,
    this.choiceTitle,
  });

  final String title;
  final String address;
  final String model;
  final String extra;
  final String credential;
  final String labels;
  final String? choice;
  final String? choiceTitle;
}

final class ServerCover extends CoverPage {
  ServerCover(this.server);

  final Server server;

  @override
  String get name => 'server:${server.name}';

  @override
  Widget build(BuildContext context) => _ServerSheet(server: server);
}

class SettingField extends StatefulWidget {
  const SettingField({
    super.key,
    required this.setting,
    required this.label,
    this.multiline = false,
    this.onSaved,
  });

  final String setting;
  final String label;
  final bool multiline;
  final void Function(String? problem)? onSaved;

  @override
  State<SettingField> createState() => _SettingFieldState();
}

class _SettingFieldState extends State<SettingField> {
  final _text = TextEditingController();
  late final AppModel _app = context.app;
  String _shown = '';

  @override
  void initState() {
    super.initState();
    _app.core.settings.addListener(_changed);
    _changed();
  }

  void _changed() {
    final saved = _app.core.settings.text(widget.setting);
    if (saved != _shown) {
      _shown = saved;
      _text.text = saved;
    }
  }

  Future<void> _save(String value) async {
    if (value == _app.core.settings.text(widget.setting)) {
      return;
    }
    final before = _app.facts();
    final place = _app.nav.place;
    final reply = await _app.core.settings.apply({widget.setting: value});
    _app.edits.record(place, before, _app.facts());
    if (!mounted) {
      _app.report(reply);
      return;
    }
    widget.onSaved?.call(reply.done ? null : replyProblem(_app, reply));
    if (!reply.done) {
      _text.text = value;
    }
  }

  @override
  void dispose() {
    unawaited(_save(_text.text));
    _app.core.settings.removeListener(_changed);
    _text.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => LabelField(
    label: widget.label,
    controller: _text,
    multiline: widget.multiline,
    height: widget.multiline ? null : 108,
    maxLength: _app.core.rule(widget.setting)?.maxLength,
    onSubmitted: _save,
    onLeft: _save,
  );
}

class SecretField extends StatefulWidget {
  const SecretField({
    super.key,
    required this.credential,
    required this.label,
    this.onSaved,
  });

  final String credential;
  final String label;
  final void Function(String? problem)? onSaved;

  @override
  State<SecretField> createState() => _SecretFieldState();
}

class _SecretFieldState extends State<SecretField> {
  final _text = TextEditingController();
  late final AppModel _app = context.app;

  Future<void> _save(String value) async {
    final secret = value.trim();
    if (secret.isEmpty) {
      return;
    }
    final reply = await _app.core.run(
      CredentialsSetCommand(credential: widget.credential, value: secret),
    );
    if (!mounted) {
      _app.report(reply);
      return;
    }
    if (reply.done) {
      _text.clear();
    }
    widget.onSaved?.call(reply.done ? null : replyProblem(_app, reply));
  }

  @override
  void dispose() {
    unawaited(_save(_text.text));
    _text.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: _app.core.credentials,
    builder: (context, _) {
      final present = _app.core.credential(widget.credential)?.present ?? false;
      return Stack(
        alignment: Alignment.centerRight,
        children: [
          LabelField(
            label: widget.label,
            controller: _text,
            obscure: true,
            saved: present,
            onSubmitted: _save,
            onLeft: _save,
          ),
          if (present)
            Padding(
              padding: const EdgeInsets.only(right: 26, top: 6),
              child: WordButton(
                label: _app.text('model_assets.action.delete'),
                onTap: () => _app.run(
                  CredentialsClearCommand(credential: widget.credential),
                ),
                builder: (context, hover, down) =>
                    const DrawnIcon(Drawn.cross, size: 30),
              ),
            ),
        ],
      );
    },
  );
}

class _ServerSheet extends StatefulWidget {
  const _ServerSheet({required this.server});

  final Server server;

  @override
  State<_ServerSheet> createState() => _ServerSheetState();
}

class _ServerSheetState extends State<_ServerSheet> {
  String? _problem;

  void _saved(String? problem) => setState(() => _problem = problem);

  Future<void> _test() async {
    final app = context.app;
    final reply = await app.core.run(const PhotoTestCoordinatesCommand());
    if (mounted) {
      _saved(reply.done ? null : replyProblem(app, reply));
    }
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: Listenable.merge([context.app.live, context.app.core.photo]),
    builder: (context, _) => _build(context),
  );

  Widget _build(BuildContext context) {
    final app = context.app;
    final text = app.text;
    final server = widget.server;
    final choice = server.choice == null ? null : app.core.rule(server.choice!);
    final photo = app.core.photo.value;
    return Stack(
      fit: StackFit.expand,
      children: [
        SheetTop.words(text(server.title)),
        SheetBody(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              SettingField(
                setting: server.address,
                label: text(
                  '${server.labels}.${server == Server.recognition ? 'endpoint' : 'base_url'}',
                ),
                onSaved: _saved,
              ),
              const SizedBox(height: 24),
              Row(
                children: [
                  Expanded(
                    child: SettingField(
                      setting: server.model,
                      label: text('${server.labels}.model'),
                      onSaved: _saved,
                    ),
                  ),
                  const SizedBox(width: 20),
                  Expanded(
                    child: SecretField(
                      credential: server.credential,
                      label: text('${server.labels}.api_key'),
                      onSaved: _saved,
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 24),
              Expanded(
                child: SettingField(
                  setting: server.extra,
                  label: text(
                    '${server.labels}.${server == Server.recognition ? 'extra' : 'extra_body'}',
                  ),
                  multiline: true,
                  onSaved: _saved,
                ),
              ),
              SizedBox(
                height: 52,
                child: Align(
                  alignment: Alignment.centerLeft,
                  child: FitText(
                    _problem ?? '',
                    size: 26,
                    color: Tones.of(context).primary,
                  ),
                ),
              ),
              if (choice != null && choice.applies) ...[
                Row(
                  children: [
                    for (final (index, option)
                        in (choice.options ?? const <Option>[]).indexed) ...[
                      if (index > 0) const SizedBox(width: 16),
                      Expanded(
                        child: KeyCap(
                          text.option(option),
                          size: KeySize.middle,
                          on: option.value ==
                              app.core.settings[server.choice!],
                          onTap: () => app.change({
                            server.choice!: option.value,
                          }),
                        ),
                      ),
                    ],
                    if (server == Server.photo) ...[
                      const SizedBox(width: 16),
                      Expanded(
                        child: KeyCap(
                          text(
                            photo?.testing ?? false
                                ? 'settings.photo.testing'
                                : 'settings.photo.test',
                          ),
                          size: KeySize.middle,
                          tone: KeyTone.go,
                          enabled: photo?.canTestCoordinates ?? false,
                          onTap: _test,
                        ),
                      ),
                    ],
                  ],
                ),
                const SizedBox(height: 12),
              ],
            ],
          ),
        ),
      ],
    );
  }
}

final class ExtensionCover extends CoverPage {
  static const _field = 'translation.http_extension_id';

  @override
  String get name => 'extension';

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    return ListenableBuilder(
      listenable: Listenable.merge([
        app.live,
        app.core.extensions,
        app.core.credentials,
      ]),
      builder: (context, _) {
        final text = app.text;
        final tones = Tones.of(context);
        final state = app.core.extensions.value;
        final options = app.core.rule(_field)?.options ?? const <Option>[];
        final chosen = app.core.settings.text(_field);
        final secrets = [
          for (final entry
              in app.core.credentials.value?.entries ?? const <Credential>[])
            if (entry.name != null && chosen.isNotEmpty) entry,
        ];
        final problem = state?.message;
        return Stack(
          fit: StackFit.expand,
          children: [
            SheetTop(
              right: 330,
              child: FitText(text('settings.http_extension.title'), size: 44),
            ),
            Positioned(
              right: 170,
              top: 26,
              child: Row(
                children: [
                  RoundKey(
                    Drawn.folder,
                    size: 64,
                    iconSize: 30,
                    label: text('settings.http_extension.open'),
                    onTap: () => app.open(state?.directory ?? ''),
                  ),
                  const SizedBox(width: 16),
                  RoundKey(
                    Drawn.fresh,
                    size: 64,
                    iconSize: 30,
                    label: text('settings.http_extension.refresh'),
                    onTap: () => app.run(const ExtensionsReloadCommand()),
                  ),
                ],
              ),
            ),
            SheetBody(
              bottom: 0,
              left: sheetLeft - 6,
              right: 58,
              child: Glide(
                builder: (context, controller) => ListView(
                  controller: controller,
                  padding: const EdgeInsets.fromLTRB(6, 2, 6, 40),
                  children: [
                    for (final option in options) ...[
                      KeyCap(
                        text.option(option),
                        size: KeySize.value,
                        on: option.value == chosen,
                        onTap: () => app.change({_field: option.value}),
                      ),
                      const SizedBox(height: 26),
                    ],
                    for (final secret in secrets) ...[
                      SecretField(
                        key: ValueKey(secret.id),
                        credential: secret.id,
                        label:
                            '${text('settings.http_extension.api_key')} · ${secret.name}',
                        onSaved: (problem) => problem == null
                            ? null
                            : app.say(
                                'settings.http_extension.credential_save_failed',
                              ),
                      ),
                      const SizedBox(height: 26),
                    ],
                    if (problem != null)
                      FitText(
                        text.message(problem),
                        size: 26,
                        lines: 2,
                        color: tones.primary,
                      ),
                    for (final broken
                        in state?.problems ?? const <ExtensionProblem>[])
                      Padding(
                        padding: const EdgeInsets.only(top: 12),
                        child: FitText(
                          '${broken.file}: ${broken.detail}',
                          size: 20,
                          lines: 3,
                          color: tones.label,
                        ),
                      ),
                  ],
                ),
              ),
            ),
          ],
        );
      },
    );
  }
}
