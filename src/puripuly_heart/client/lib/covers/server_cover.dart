import 'dart:async';
import 'dart:io';

import 'package:flutter/widgets.dart';

import '../app/choosing.dart';
import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../app/toasts.dart';
import '../core/catalog.dart';
import '../core/protocol.dart';
import '../ui/fit_text.dart';
import '../ui/glide.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/list_bar.dart';
import '../ui/tokens.dart';
import 'engine_cover.dart';
import 'kept_field.dart';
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
    title: 'settings.photo.model.custom',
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
  ServerCover(this.server, {this.slot});

  final Server server;
  final int? slot;

  @override
  String get name => 'server:${server.name}:${slot ?? ''}';

  @override
  Widget build(BuildContext context) =>
      _ServerSheet(server: server, choosing: context.app.choosing(slot));
}

typedef Problem = void Function(String? problem);

class SettingField extends StatefulWidget {
  const SettingField({
    super.key,
    required this.choosing,
    required this.setting,
    required this.label,
    required this.onProblem,
    this.multiline = false,
  });

  final Choosing choosing;
  final String setting;
  final String label;
  final Problem onProblem;
  final bool multiline;

  @override
  State<SettingField> createState() => _SettingFieldState();
}

class _SettingFieldState extends State<SettingField> {
  final _text = TextEditingController();
  late final AppModel _app = context.app;
  late final Where _view;
  String _shown = '';
  String? _refused;
  String? _sent;
  Future<bool>? _sending;

  String get _saved => widget.choosing[widget.setting] as String? ?? '';

  @override
  void initState() {
    super.initState();
    _view = _app.nav.view;
    widget.choosing.addListener(_changed);
    _changed();
  }

  void _changed() {
    if (_sending != null) {
      return;
    }
    final saved = _saved;
    if (saved != _shown) {
      if (_text.text == _shown) {
        _text.text = saved;
      }
      _shown = saved;
    }
  }

  Future<bool> save() {
    final value = _text.text;
    if (_sending case final sending? when value == _sent) {
      return sending;
    }
    if (_sending == null && value == _shown) {
      widget.onProblem(null);
      return Future.value(true);
    }
    return _send(value);
  }

  Future<bool> _send(String value) {
    _sent = value;
    late final Future<bool> sending;
    Future<bool> run() async {
      final reply = await widget.choosing.save({
        widget.setting: value,
      }, view: _view);
      if (!mounted) {
        _app.report(reply);
        return reply.done;
      }
      if (_sending != sending) {
        return reply.done;
      }
      _sending = null;
      _sent = null;
      _refused = reply.done ? null : value;
      _shown = _saved;
      if (reply.done && _text.text == value) {
        _text.text = _shown;
      }
      widget.onProblem(reply.done ? null : replyProblem(_app, reply));
      return reply.done;
    }

    return _sending = sending = run();
  }

  Future<void> _delete() async {
    _text.clear();
    final reply = await widget.choosing.save({widget.setting: ''}, view: _view);
    _app.report(reply);
  }

  @override
  void dispose() {
    final draft = _text.text;
    if (draft != _sent && draft != _shown && draft != _refused) {
      scheduleMicrotask(() => unawaited(_send(draft)));
    }
    widget.choosing.removeListener(_changed);
    _text.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: widget.choosing,
    builder: (context, _) => KeptField(
      label: widget.label,
      controller: _text,
      multiline: widget.multiline,
      maxLength: widget.choosing.rule(widget.setting)?.maxLength,
      kept: widget.choosing.withheld(widget.setting),
      onSubmitted: (_) => save(),
      onLeft: (_) => save(),
      onDelete: _delete,
    ),
  );
}

class SecretField extends StatefulWidget {
  const SecretField({
    super.key,
    required this.credential,
    required this.label,
    required this.onProblem,
  });

  final String credential;
  final String label;
  final Problem onProblem;

  @override
  State<SecretField> createState() => _SecretFieldState();
}

class _SecretFieldState extends State<SecretField> {
  final _text = TextEditingController();
  late final AppModel _app = context.app;
  String? _refused;
  String? _sent;
  Future<bool>? _sending;

  Future<bool> save() {
    final secret = _text.text.trim();
    if (_sending case final sending? when secret == _sent) {
      return sending;
    }
    if (secret.isEmpty) {
      widget.onProblem(null);
      return Future.value(true);
    }
    return _sending = _send(secret);
  }

  Future<bool> _send(String secret) async {
    _sent = secret;
    final reply = await _app.core.run(
      CredentialsSetCommand(credential: widget.credential, value: secret),
    );
    if (!mounted) {
      _app.report(reply);
      return reply.done;
    }
    if (_sent == secret) {
      _sent = null;
      _sending = null;
    }
    _refused = reply.done ? null : secret;
    if (reply.done && _text.text.trim() == secret) {
      _text.clear();
    }
    widget.onProblem(reply.done ? null : replyProblem(_app, reply));
    return reply.done;
  }

  @override
  void dispose() {
    final secret = _text.text.trim();
    if (secret.isNotEmpty && secret != _sent && secret != _refused) {
      scheduleMicrotask(() => unawaited(_send(secret)));
    }
    _text.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: _app.core.credentials,
    builder: (context, _) => KeptField(
      label: widget.label,
      controller: _text,
      obscure: true,
      kept: _app.core.credential(widget.credential)?.present ?? false,
      onSubmitted: (_) => save(),
      onLeft: (_) => save(),
      onReveal: () => revealKey(_app, widget.credential),
      onDelete: () => unawaited(
        _app.run(CredentialsClearCommand(credential: widget.credential)),
      ),
    ),
  );
}

class _ServerSheet extends StatefulWidget {
  const _ServerSheet({required this.server, required this.choosing});

  final Server server;
  final Choosing choosing;

  @override
  State<_ServerSheet> createState() => _ServerSheetState();
}

class _ServerSheetState extends State<_ServerSheet> {
  static const _test = 'test';

  final _address = GlobalKey<_SettingFieldState>();
  final _model = GlobalKey<_SettingFieldState>();
  final _secret = GlobalKey<_SecretFieldState>();
  final _extra = GlobalKey<_SettingFieldState>();
  final _problems = <String, String>{};
  bool _busy = false;

  Problem _about(String field) => (problem) {
    if (problem != _problems[field]) {
      setState(
        () => problem == null
            ? _problems.remove(field)
            : _problems[field] = problem,
      );
    }
  };

  Future<bool> _save() async {
    for (final save in [
      () => _address.currentState!.save(),
      () => _model.currentState!.save(),
      () => _secret.currentState!.save(),
      () => _extra.currentState!.save(),
    ]) {
      if (!await save() || !mounted) {
        return false;
      }
    }
    return true;
  }

  Future<void> _choose(Option option) async {
    _about(_test)(null);
    await _save();
    await widget.choosing.write({widget.server.choice!: option.value});
  }

  Future<void> _measure() async {
    if (_busy) {
      return;
    }
    _busy = true;
    final app = context.app;
    final cover = CoverScope.of(context);
    final saved = await _save();
    final server = widget.server;
    if (saved &&
        [
          server.address,
          server.model,
        ].every((key) => widget.choosing[key] != '')) {
      final reply = await app.core.run(const PhotoTestCoordinatesCommand());
      if (mounted) {
        _about(_test)(reply.done ? null : replyProblem(app, reply));
      }
    } else if (mounted) {
      cover.shake.value++;
    }
    _busy = false;
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: Listenable.merge([
      widget.choosing,
      context.app.core.catalog,
      context.app.core.photo,
    ]),
    builder: (context, _) => _build(context),
  );

  Widget _build(BuildContext context) {
    final app = context.app;
    final text = app.text;
    final server = widget.server;
    final choosing = widget.choosing;
    final choice = server.choice == null ? null : choosing.rule(server.choice!);
    final photo = app.core.photo.value;
    Widget setting(
      Key key,
      String setting,
      String label, {
      bool multiline = false,
    }) => SettingField(
      key: key,
      choosing: choosing,
      setting: setting,
      label: text('${server.labels}.$label'),
      multiline: multiline,
      onProblem: _about(setting),
    );
    final recognition = server == Server.recognition;
    return Stack(
      fit: StackFit.expand,
      children: [
        SheetTop.words(text(server.title)),
        SheetBody(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              setting(
                _address,
                server.address,
                recognition ? 'endpoint' : 'base_url',
              ),
              const SizedBox(height: 24),
              Row(
                children: [
                  Expanded(child: setting(_model, server.model, 'model')),
                  const SizedBox(width: 20),
                  Expanded(
                    child: SecretField(
                      key: _secret,
                      credential: server.credential,
                      label: text('${server.labels}.api_key'),
                      onProblem: _about(server.credential),
                    ),
                  ),
                ],
              ),
              const SizedBox(height: 24),
              Expanded(
                child: setting(
                  _extra,
                  server.extra,
                  recognition ? 'extra' : 'extra_body',
                  multiline: true,
                ),
              ),
              SizedBox(
                height: 58,
                child: Align(
                  alignment: Alignment.centerLeft,
                  child: FitText(
                    [
                      for (final field in [
                        server.address,
                        server.model,
                        server.credential,
                        server.extra,
                        _test,
                      ])
                        ?_problems[field],
                    ].join('\n'),
                    size: 26,
                    lines: 2,
                    height: 1.2,
                    color: Tones.of(context).primary,
                  ),
                ),
              ),
              if (choice != null && choice.applies) ...[
                SizedBox(
                  height: 58,
                  child: Row(
                    children: [
                      Expanded(
                        child: Padding(
                          padding: const EdgeInsets.only(left: 6),
                          child: FitText(
                            text(server.choiceTitle!),
                            size: 28,
                            color: Tones.of(context).label,
                          ),
                        ),
                      ),
                      if (server == Server.photo) ...[
                        const SizedBox(width: 20),
                        KeyCap(
                          text(
                            photo?.testing ?? false
                                ? 'settings.photo.testing'
                                : 'settings.photo.test',
                          ),
                          size: KeySize.sub,
                          width: 320,
                          tone: KeyTone.go,
                          enabled: photo?.canTestCoordinates ?? false,
                          onTap: _measure,
                        ),
                      ],
                    ],
                  ),
                ),
                const SizedBox(height: 20),
                Row(
                  children: [
                    for (final (index, option)
                        in (choice.options ?? const <Option>[]).indexed) ...[
                      if (index > 0) const SizedBox(width: 16),
                      Expanded(
                        child: _choice(
                          splitNote(text.option(option)),
                          on: option.value == choosing[server.choice!],
                          onTap: () => _choose(option),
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

  Widget _choice(
    (String, String) words, {
    required bool on,
    required VoidCallback onTap,
  }) => KeyCap(
    words.$1,
    note: words.$2,
    size: KeySize.middle,
    on: on,
    onTap: onTap,
  );
}

final class ExtensionCover extends CoverPage {
  ExtensionCover({this.slot});

  static const _field = 'translation.http_extension_id';

  final int? slot;

  @override
  String get name => 'extension:${slot ?? ''}';

  Future<void> _open(AppModel app, String directory) async {
    try {
      await Directory(directory).create(recursive: true);
    } on FileSystemException {
      app.say(
        'settings.http_extension.open_folder_failed',
        tone: ToastTone.warn,
      );
      return;
    }
    app.openFolder(directory);
  }

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    final choosing = app.choosing(slot);
    return ListenableBuilder(
      listenable: Listenable.merge([
        choosing,
        app.core.catalog,
        app.core.extensions,
        app.core.credentials,
      ]),
      builder: (context, _) {
        final text = app.text;
        final tones = Tones.of(context);
        final state = app.core.extensions.value;
        final options = choosing.rule(_field)?.options ?? const <Option>[];
        final chosen = choosing[_field] as String? ?? '';
        final id = chosen.replaceAll('%', '%25').replaceAll('.', '%2E');
        final secrets = [
          for (final entry
              in app.core.credentials.value?.entries ?? const <Credential>[])
            if (chosen.isNotEmpty && entry.id.startsWith('http_extension.$id.'))
              entry,
        ];
        final problem = state?.message;
        void open() => unawaited(_open(app, state!.directory));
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
                    onTap: state == null ? null : open,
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
              right: 58 - ListBar.width,
              child: Glide(
                bar: true,
                builder: (context, controller) => ListView(
                  controller: controller,
                  padding: const EdgeInsets.fromLTRB(
                    6,
                    2,
                    6 + ListBar.width,
                    40,
                  ),
                  children: [
                    for (final option in options) ...[
                      KeyCap(
                        text.option(option),
                        note: describe(text, option).replaceAll('\n', ' '),
                        size: KeySize.value,
                        on: option.value == chosen,
                        onTap: () => choosing.write({_field: option.value}),
                      ),
                      const SizedBox(height: 26),
                    ],
                    for (final secret in secrets) ...[
                      SecretField(
                        key: ValueKey(secret.id),
                        credential: secret.id,
                        label:
                            '${text('settings.http_extension.api_key')} · ${secret.name}',
                        onProblem: (problem) => problem == null
                            ? null
                            : app.say(
                                'settings.http_extension.credential_save_failed',
                                tone: ToastTone.warn,
                              ),
                      ),
                      const SizedBox(height: 26),
                    ],
                    if (problem != null)
                      Padding(
                        padding: const EdgeInsets.only(left: 6),
                        child: FitText(
                          text.message(problem),
                          size: 26,
                          lines: 2,
                          color: tones.primary,
                        ),
                      ),
                    for (final broken
                        in state?.problems ?? const <ExtensionProblem>[])
                      Padding(
                        padding: const EdgeInsets.only(left: 6, top: 12),
                        child: FitText(
                          '${broken.file}: ${broken.detail}',
                          size: 20,
                          lines: 3,
                          color: tones.label,
                        ),
                      ),
                    if (state != null)
                      Padding(
                        padding: const EdgeInsets.only(left: 6, top: 12),
                        child: Align(
                          alignment: Alignment.centerLeft,
                          child: WordButton(
                            onTap: open,
                            builder: (context, hover, down) => FitText(
                              '${text('settings.http_extension.path')} · ${state.directory}',
                              size: 22,
                              lines: 2,
                              height: 1.3,
                            ),
                          ),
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
