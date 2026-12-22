import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/links.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../core/catalog.dart';
import '../core/link.dart';
import '../core/protocol.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'engine_cover.dart';
import 'account_cover.dart';
import 'free_tier_cover.dart';
import 'qwen_cover.dart';
import 'sign_in_cover.dart';

const keyNames = {
  'deepgram_api_key': 'Deepgram',
  'elevenlabs_scribe_api_key': 'ElevenLabs Scribe',
  'gemini_api_key': 'Gemini',
  'soniox_api_key': 'Soniox',
  'openrouter_api_key': 'OpenRouter',
  'deepseek_api_key': 'DeepSeek',
  'openai_api_key': 'OpenAI',
};

String keyName(AppModel app, String id) {
  final known = keyNames[id];
  if (known != null) {
    return known;
  }
  final credential = app.core.credential(id);
  final label = credential?.label;
  return credential?.name ?? (label == null ? id : app.text.message(label));
}

bool isQwen(String id) => id.startsWith('alibaba_api_key');

String qwenRegion(String id) => id.substring('alibaba_api_key_'.length);

int savedKeys(AppModel app) =>
    keyNames.keys
        .where((id) => app.core.credential(id)?.present ?? false)
        .length +
    (hasQwen(app) ? 1 : 0);

bool hasQwen(AppModel app) =>
    app.core.credential('alibaba_api_key_${_region(app)}')?.present ?? false;

String _region(AppModel app) {
  final region = app.core.settings.text('translation.qwen.region');
  return region.isEmpty ? 'beijing' : region;
}

CoverPage coverForKey(
  AppModel app,
  String id, {
  bool warn = false,
  VoidCallback? then,
  VoidCallback? useLocal,
}) => isQwen(id)
    ? QwenCover(
        region: qwenRegion(id),
        warn: warn,
        then: then,
        useLocal: useLocal,
      )
    : KeyCover(id, warn: warn, then: then, useLocal: useLocal);

final class KeysCover extends CoverPage {
  @override
  String get name => 'keys';

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    return ListenableBuilder(
      listenable: Listenable.merge([
        app.core.credentials,
        app.core.settings,
        app.core.choices,
        app.core.dashboard,
      ]),
      builder: (context, _) {
        final text = app.text;
        final (free, note) = splitNote(text('provider.rolling_free'));
        final missing =
            {
                  app.core.dashboard.value?.talk.needs,
                  app.core.dashboard.value?.listen.needs,
                }.nonNulls
                .where((need) => need.kind == NeedKind.credential)
                .map((need) => need.id);
        Widget key(String id, {bool big = false}) => _KeyKey(
          name: isQwen(id) ? 'Qwen' : keyName(app, id),
          note: isQwen(id) && hasQwen(app)
              ? text('region.${_region(app)}')
              : '',
          present: isQwen(id)
              ? hasQwen(app)
              : app.core.credential(id)?.present ?? false,
          failed: isQwen(id)
              ? _failed(app, 'alibaba_api_key_${_region(app)}')
              : _failed(app, id),
          missing: missing.contains(id),
          big: big,
          onTap: () => app.nav.open(coverForKey(app, id)),
        );
        return Stack(
          fit: StackFit.expand,
          children: [
            SheetTop.words(text('settings.section.api_keys')),
            SheetBody(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  WordButton(
                    onTap: () => app.nav.open(FreeTierCover()),
                    label: '$free $note',
                    builder: (context, hover, down) => Row(
                      mainAxisSize: MainAxisSize.min,
                      children: [
                        Padding(
                          padding: const EdgeInsets.only(left: 4, bottom: 12),
                          child: FitText('$free $note', size: 26, height: 1.2),
                        ),
                        const Padding(
                          padding: EdgeInsets.only(left: 12, bottom: 12),
                          child: DrawnIcon(Drawn.pen, size: 22),
                        ),
                      ],
                    ),
                  ),
                  Row(
                    children: [
                      for (final (index, id) in const [
                        'deepgram_api_key',
                        'elevenlabs_scribe_api_key',
                        'gemini_api_key',
                      ].indexed) ...[
                        if (index > 0) const SizedBox(width: 16),
                        Expanded(child: key(id, big: true)),
                      ],
                    ],
                  ),
                  const SizedBox(height: 56),
                  Row(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Expanded(
                        flex: 3616,
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            SheetHeading(
                              text('settings.section.stt'),
                              size: 26,
                            ),
                            Row(
                              children: [
                                Expanded(child: key('soniox_api_key')),
                                const SizedBox(width: 16),
                                Expanded(
                                  child: key('alibaba_api_key_${_region(app)}'),
                                ),
                              ],
                            ),
                          ],
                        ),
                      ),
                      const SizedBox(width: 32),
                      Expanded(
                        flex: 5424,
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            SheetHeading(
                              text('settings.section.translation'),
                              size: 26,
                            ),
                            Row(
                              children: [
                                Expanded(child: key('openrouter_api_key')),
                                const SizedBox(width: 16),
                                Expanded(child: key('deepseek_api_key')),
                                const SizedBox(width: 16),
                                Expanded(child: key('openai_api_key')),
                              ],
                            ),
                          ],
                        ),
                      ),
                    ],
                  ),
                  const SizedBox(height: 36),
                  const AccountKeys(),
                ],
              ),
            ),
          ],
        );
      },
    );
  }

  static bool _failed(AppModel app, String id) =>
      app.core.credential(id)?.verification == CredentialVerification.failed;
}

class _KeyKey extends StatelessWidget {
  const _KeyKey({
    required this.name,
    required this.note,
    required this.present,
    required this.failed,
    required this.missing,
    required this.big,
    required this.onTap,
  });

  final String name;
  final String note;
  final bool present;
  final bool failed;
  final bool missing;
  final bool big;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final warn = failed || (missing && !present);
    final tones = Tones.of(context);
    return Enter(
      kind: EnterKind.key,
      child: Slab(
        kind: keyKind(
          context,
          depth: big ? 16 : 14,
          strong: true,
          tone: warn ? KeyTone.warn : (big ? KeyTone.tonal : KeyTone.normal),
        ),
        height: big ? 260 : 172,
        on: present && !warn,
        onTap: onTap,
        label: name,
        child: Stack(
          children: [
            Positioned(
              left: big ? 26 : 20,
              right: big ? 26 : 20,
              bottom: big ? 24 : 20,
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  FitText(name, size: big ? 38 : 28, height: 1.16),
                  if (note.isNotEmpty)
                    FitText(note, size: 20, height: 1.25, opacity: .72),
                ],
              ),
            ),
            if (!present || warn)
              Positioned(
                left: big ? 26 : null,
                right: big ? null : 16,
                top: big ? 28 : 18,
                child: DrawnIcon(
                  Drawn.key,
                  size: big ? 48 : 26,
                  color: warn ? null : tones.skin,
                ),
              ),
          ],
        ),
      ),
    );
  }
}

enum KeyWork { idle, verifying, verified }

final class KeyCover extends CoverPage {
  KeyCover(this.id, {this.warn = false, this.then, this.useLocal});

  final String id;
  final bool warn;
  final VoidCallback? then;
  final VoidCallback? useLocal;

  @override
  String get name => 'key:$id';

  @override
  bool get once => true;

  @override
  bool get keepsPlainStart => true;

  @override
  CoverTone get tone => warn ? CoverTone.warn : CoverTone.plain;

  @override
  Widget build(BuildContext context) => _KeySheet(page: this);
}

String replyProblem(AppModel app, Reply reply) {
  final message = reply.operation?.message;
  return message == null
      ? app.text('api_key.status.error')
      : app.text.message(message);
}

class _KeySheet extends StatefulWidget {
  const _KeySheet({required this.page});

  final KeyCover page;

  @override
  State<_KeySheet> createState() => _KeySheetState();
}

class _KeySheetState extends State<_KeySheet> {
  KeyWork _work = KeyWork.idle;
  String? _problem;
  bool _sure = false;
  final _typed = TextEditingController();
  final _focus = FocusNode();

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addPostFrameCallback((_) => _focus.requestFocus());
  }

  @override
  void dispose() {
    _typed.dispose();
    _focus.dispose();
    super.dispose();
  }

  int _length = 0;

  void _entered(String value) {
    final pasted = value.length - _length > 6;
    _length = value.length;
    if (pasted) {
      unawaited(_take(context.app, value.trim()));
    }
  }

  Future<void> _paste() async {
    final app = context.app;
    final typed = _typed.text.trim();
    final value = typed.isNotEmpty
        ? typed
        : (await Clipboard.getData(Clipboard.kTextPlain))?.text?.trim() ?? '';
    if (value.isEmpty) {
      if (mounted) {
        CoverScope.of(context).shake.value++;
      }
      return;
    }
    await _take(app, value);
  }

  Future<void> _take(AppModel app, String value) async {
    if (_work != KeyWork.idle || !mounted) {
      return;
    }
    setState(() {
      _work = KeyWork.verifying;
      _problem = null;
      _sure = false;
    });
    final reply = await app.core.run(
      CredentialsSetCommand(credential: widget.page.id, value: value),
    );
    if (!mounted) {
      return;
    }
    final status = reply.operation?.status;
    if (status != OperationStatus.applied && status != OperationStatus.noop) {
      setState(() {
        _work = KeyWork.idle;
        _problem = replyProblem(app, reply);
        _typed.clear();
      });
      CoverScope.of(context).shake.value++;
      return;
    }
    setState(() => _work = KeyWork.verified);
    await Future<void>.delayed(const Duration(milliseconds: 700));
    if (mounted && CoverScope.isOpen(context)) {
      app.nav.close(page: widget.page, wash: widget.page.warn);
      widget.page.then?.call();
    }
  }

  void _delete() {
    if (!_sure) {
      setState(() => _sure = true);
      return;
    }
    setState(() {
      _sure = false;
      _problem = null;
    });
    unawaited(
      context.app.run(CredentialsClearCommand(credential: widget.page.id)),
    );
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: Listenable.merge([context.app.core.credentials, _typed]),
    builder: (context, _) => _build(context),
  );

  Widget _build(BuildContext context) {
    final app = context.app;
    final text = app.text;
    final page = widget.page;
    final credential = app.core.credential(page.id);
    final present = credential?.present ?? false;
    final ink = Ink.of(context);
    final busy = _work != KeyWork.idle;
    final problem =
        _problem ??
        (credential?.verification == CredentialVerification.failed &&
                credential?.message != null
            ? text.message(credential!.message!)
            : null);
    final says = switch (_work) {
      KeyWork.verifying => text('api_key.status.verifying'),
      KeyWork.verified => text('api_key.status.success'),
      KeyWork.idle when _typed.text.isNotEmpty => '•' * _typed.text.length,
      KeyWork.idle =>
        problem ?? (present ? '••••••••••••' : text('api_key.status.needed')),
    };
    return Stack(
      fit: StackFit.expand,
      children: [
        Positioned(
          right: -70 + 64,
          bottom: -150 + 34,
          child: IgnorePointer(
            child: Transform.rotate(
              angle: -.41888,
              child: DrawnIcon(
                Drawn.key,
                size: 760,
                color: ink.withValues(alpha: .16),
              ),
            ),
          ),
        ),
        SheetBody(
          child: Stack(
            children: [
              Positioned(
                left: 12,
                top: 10,
                right: 0,
                child: Align(
                  alignment: Alignment.centerLeft,
                  child: Enter(
                    kind: EnterKind.item,
                    child: Mark(
                      on: busy,
                      slow: _work == KeyWork.verifying,
                      color: ink.withValues(alpha: .34),
                      child: FitText(
                        keyName(app, page.id),
                        size: 150,
                        height: 1.15,
                      ),
                    ),
                  ),
                ),
              ),
              Positioned(
                left: 12,
                right: 12,
                top: 197,
                child: Enter(
                  kind: EnterKind.item,
                  child: SizedBox(
                    height: 130,
                    child: Align(
                      alignment: Alignment.topLeft,
                      child: FitText(says, size: 44, lines: 2, height: 1.35),
                    ),
                  ),
                ),
              ),
              Positioned(
                left: 0,
                top: 330,
                width: 1,
                height: 1,
                child: ClipRect(
                  child: OverflowBox(
                    maxWidth: 300,
                    maxHeight: 40,
                    alignment: Alignment.bottomRight,
                    child: Entry(
                      controller: _typed,
                      focusNode: _focus,
                      obscure: true,
                      onChanged: _entered,
                      onSubmitted: (value) => _take(app, value.trim()),
                    ),
                  ),
                ),
              ),
              if (!busy)
                Positioned(
                  left: 12,
                  bottom: 32,
                  width: 480,
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      KeyCap(
                        _typed.text.isEmpty
                            ? text('api_key.action.paste')
                            : text('presets.apply'),
                        size: KeySize.value,
                        tone: KeyTone.go,
                        onTap: _paste,
                      ),
                      if (page.id == 'openrouter_api_key') ...[
                        const SizedBox(height: 26),
                        KeyCap(
                          text('settings.openrouter_authenticate'),
                          size: KeySize.middle,
                          onTap: () {
                            app.nav.close(page: page, wash: page.warn);
                            app.nav.open(
                              SignInCover(Provider.openrouter, then: page.then),
                            );
                          },
                        ),
                      ],
                      const SizedBox(height: 38),
                      Row(
                        children: [
                          Flexible(
                            child: FlatWord(
                              text('settings.api_keys_guide'),
                              ink: page.warn
                                  ? ink.withValues(alpha: .85)
                                  : null,
                              onTap: () => app.open(apiGuideUrl(text.locale)),
                            ),
                          ),
                          if (credential?.links.firstOrNull
                              case final link?) ...[
                            const SizedBox(width: 36),
                            Flexible(
                              child: FlatWord(
                                Uri.parse(link.url).host,
                                ink: page.warn
                                    ? ink.withValues(alpha: .85)
                                    : null,
                                onTap: () => app.open(link.url),
                              ),
                            ),
                          ],
                          if (present) ...[
                            const SizedBox(width: 36),
                            Flexible(
                              child: FlatWord(
                                text(
                                  _sure
                                      ? 'model_assets.action.delete_confirm'
                                      : 'model_assets.action.delete',
                                ),
                                ink: page.warn
                                    ? ink.withValues(alpha: .85)
                                    : null,
                                onTap: _delete,
                              ),
                            ),
                          ],
                        ],
                      ),
                      if (page.useLocal case final useLocal?) ...[
                        const SizedBox(height: 26),
                        FlatWord(
                          text('api_key.action.use_local'),
                          ink: page.warn ? ink.withValues(alpha: .85) : null,
                          onTap: () {
                            app.nav.close(page: page, wash: true);
                            useLocal();
                          },
                        ),
                      ],
                    ],
                  ),
                ),
            ],
          ),
        ),
      ],
    );
  }
}
