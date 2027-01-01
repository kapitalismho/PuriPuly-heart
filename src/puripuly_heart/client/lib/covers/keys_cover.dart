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
import 'account_cover.dart';
import 'asking.dart';
import 'engine_cover.dart';
import 'free_tier_cover.dart';
import 'kept_field.dart';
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

bool hasQwen(AppModel app) =>
    app.core.credential('alibaba_api_key_${_region(app)}')?.present ?? false;

int verifiedKeys(AppModel app) {
  final qwen = 'alibaba_api_key_${_region(app)}';
  return (app.core.credentials.value?.entries ?? const [])
      .where(
        (entry) =>
            (keyNames.containsKey(entry.id) || entry.id == qwen) &&
            entry.present &&
            !unproven(entry),
      )
      .length;
}

bool unproven(Credential? credential) =>
    credential != null &&
    credential.present &&
    credential.verifiable &&
    credential.verification != CredentialVerification.verified;

String? rejection(AppModel app, Credential? credential) =>
    credential?.verification == CredentialVerification.failed &&
        credential?.message != null
    ? app.text.message(credential!.message!)
    : null;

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
          credential: app.core.credential(id),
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
                  const SizedBox(height: 77),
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
                  const SizedBox(height: 28),
                  const AccountKeys(),
                ],
              ),
            ),
          ],
        );
      },
    );
  }
}

class _KeyKey extends StatelessWidget {
  const _KeyKey({
    required this.name,
    required this.note,
    required this.credential,
    required this.missing,
    required this.big,
    required this.onTap,
  });

  final String name;
  final String note;
  final Credential? credential;
  final bool missing;
  final bool big;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final present = credential?.present ?? false;
    final checking =
        credential?.verification == CredentialVerification.verifying;
    final warn = !checking && unproven(credential) || missing && !present;
    final tones = Tones.of(context);
    return Enter(
      kind: EnterKind.key,
      child: Slab(
        kind: keyKind(
          context,
          depth: big ? Depth.tile : Depth.value,
          strong: true,
          calm: true,
          tone: warn ? KeyTone.warn : (big ? KeyTone.tonal : KeyTone.normal),
        ),
        height: big ? 260 : 172,
        on: present && !warn && !checking,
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
  Widget build(BuildContext context) => KeySheet(
    page: this,
    credential: id,
    title: keyName(context.app, id),
    warn: warn,
    then: then,
    useLocal: useLocal,
  );
}

String replyProblem(AppModel app, Reply reply) {
  final message = reply.operation?.message;
  if (message != null) {
    return app.text.message(message);
  }
  return app.text(
    reply.operation == null && app.core.phase.value != LinkPhase.ready
        ? 'core.restarting'
        : 'operation.failed',
  );
}

bool accepted(Reply reply) => switch (reply.operation?.status) {
  OperationStatus.applied || OperationStatus.noop => true,
  _ => false,
};

class KeySheet extends StatefulWidget {
  const KeySheet({
    super.key,
    required this.page,
    required this.credential,
    required this.title,
    required this.warn,
    required this.then,
    required this.useLocal,
    this.problem,
    this.onOther,
    this.onChecking,
    this.server,
  });

  final CoverPage page;
  final String credential;
  final String title;
  final bool warn;
  final VoidCallback? then;
  final VoidCallback? useLocal;
  final String? problem;
  final Future<String?>? Function(String value)? onOther;
  final ValueChanged<Future<Reply>>? onChecking;
  final Widget? server;

  @override
  State<KeySheet> createState() => _KeySheetState();
}

class _KeySheetState extends State<KeySheet> {
  late final AppModel _app = context.app;
  KeyWork _work = KeyWork.idle;
  bool _again = false;
  bool _following = false;
  int _check = 0;
  String? _problem;
  bool _open = false;
  String? _shown;
  int _length = 0;
  late final _asking = Asking(() => setState(() {}));
  final _typed = TextEditingController();
  final _focus = FocusNode();

  @override
  void initState() {
    super.initState();
    _app.core.credentials.addListener(_follow);
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (!mounted) {
        return;
      }
      _focus.requestFocus();
      _follow();
      if (!_following && unproven(_credential)) {
        unawaited(_checkAgain());
      }
    });
  }

  Credential? get _credential => _app.core.credential(widget.credential);

  void _follow() {
    final state = _credential?.verification;
    if (_following) {
      if (state == CredentialVerification.verifying) {
        return;
      }
      _following = false;
      if (state == CredentialVerification.verified) {
        unawaited(_verified(_app, _check, close: widget.then != null));
      } else {
        setState(() => _work = KeyWork.idle);
      }
    } else if (_work == KeyWork.idle &&
        state == CredentialVerification.verifying) {
      _check++;
      setState(() {
        _following = true;
        _work = KeyWork.verifying;
        _again = true;
        _problem = null;
      });
    }
  }

  @override
  void dispose() {
    _app.core.credentials.removeListener(_follow);
    _asking.dispose();
    _typed.dispose();
    _focus.dispose();
    super.dispose();
  }

  bool get _busy => _work != KeyWork.idle && !_again;

  void _put(String value) {
    _typed.text = value;
    _length = value.length;
  }

  void _entered(String value) {
    final pasted = value.length - _length > 6;
    _length = value.length;
    _shown = null;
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
    if (_busy || !mounted) {
      return;
    }
    if (value.isEmpty) {
      CoverScope.of(context).shake.value++;
      return;
    }
    _asking.stop();
    if (widget.onOther?.call(value) case final other?) {
      setState(() {
        _problem = null;
        _shown = null;
        _put('');
      });
      final problem = await other;
      if (mounted && problem != null) {
        setState(() => _problem = problem);
        CoverScope.of(context).shake.value++;
      }
      return;
    }
    final check = ++_check;
    setState(() {
      _following = false;
      _work = KeyWork.verifying;
      _again = false;
      _problem = null;
      _open = false;
      _shown = null;
    });
    final reply = await app.core.run(
      CredentialsSetCommand(credential: widget.credential, value: value),
    );
    if (!mounted || check != _check) {
      return;
    }
    if (!accepted(reply)) {
      setState(() {
        _work = KeyWork.idle;
        _problem = replyProblem(app, reply);
        _put(reply.operation == null ? value : '');
      });
      CoverScope.of(context).shake.value++;
      return;
    }
    await _verified(app, check, close: true);
  }

  Future<void> _checkAgain() async {
    final app = context.app;
    final check = ++_check;
    setState(() {
      _work = KeyWork.verifying;
      _again = true;
    });
    final checking = app.core.run(
      CredentialsVerifyCommand(credential: widget.credential),
    );
    widget.onChecking?.call(checking);
    final reply = await checking;
    if (!mounted || check != _check) {
      return;
    }
    if (accepted(reply)) {
      await _verified(app, check, close: widget.then != null);
    } else {
      setState(() => _work = KeyWork.idle);
    }
  }

  Future<void> _verified(AppModel app, int check, {required bool close}) async {
    setState(() => _work = KeyWork.verified);
    await Future<void>.delayed(const Duration(milliseconds: 700));
    if (!mounted || check != _check) {
      return;
    }
    if (!close || _again && _typed.text.isNotEmpty) {
      setState(() => _work = KeyWork.idle);
    } else if (CoverScope.isOpen(context)) {
      app.nav.close(page: widget.page, wash: widget.warn);
      widget.then?.call();
    }
  }

  void _delete() => _asking.press(widget.page, () {
    final app = context.app;
    setState(() {
      _check++;
      _following = false;
      _work = KeyWork.idle;
      _problem = null;
      _open = false;
      _shown = null;
    });
    unawaited(app.run(CredentialsClearCommand(credential: widget.credential)));
  });

  Future<void> _look() async {
    final stored = !_open && _typed.text.isEmpty;
    setState(() {
      _open = !_open;
      _shown = null;
    });
    if (!stored) {
      return;
    }
    final value = await revealKey(context.app, widget.credential);
    if (mounted && _open && _typed.text.isEmpty) {
      setState(() {
        _open = value != null;
        _shown = value;
      });
    }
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
    final warn = widget.warn;
    final credential = _credential;
    final present = credential?.present ?? false;
    final ink = Ink.of(context);
    final words = warn ? ink.withValues(alpha: .85) : null;
    final typed = _typed.text;
    final bare = _busy || !_open
        ? null
        : typed.isEmpty
        ? _shown
        : typed;
    final says = switch (_work) {
      _ when !_busy && typed.isNotEmpty => List.filled(
        typed.length,
        '•',
      ).join('\u200B'),
      KeyWork.verifying => text('api_key.status.verifying'),
      KeyWork.verified => text('api_key.status.success'),
      KeyWork.idle =>
        _problem ??
            widget.problem ??
            rejection(app, credential) ??
            (present
                ? hiddenKey
                : widget.credential == 'gemini_api_key'
                ? text('api_key.status.needed_free_tier')
                : text('api_key.status.needed')),
    };
    return Stack(
      fit: StackFit.expand,
      children: [
        GestureDetector(
          behavior: HitTestBehavior.opaque,
          excludeFromSemantics: true,
          onTap: _focus.requestFocus,
        ),
        Positioned(
          right: -70,
          bottom: -150,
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
                      on: _work != KeyWork.idle,
                      slow: _work == KeyWork.verifying,
                      color: ink.withValues(alpha: .34),
                      child: FitText(widget.title, size: 150, height: 1.15),
                    ),
                  ),
                ),
              ),
              Positioned(
                left: 12,
                right: 12,
                top: 191,
                child: Enter(
                  kind: EnterKind.item,
                  child: SizedBox(
                    height: 130,
                    child: Row(
                      spacing: 24,
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Flexible(
                          child: bare == null
                              ? FitText(says, size: 44, lines: 2, height: 1.35)
                              : KeyText(bare, size: 44, lines: 2, height: 1.35),
                        ),
                        if (!_busy && (present || typed.isNotEmpty))
                          Padding(
                            padding: const EdgeInsets.only(top: 3),
                            child: RevealEye(
                              open: _open,
                              size: 38,
                              color: warn ? ink.withValues(alpha: .7) : null,
                              onTap: _look,
                            ),
                          ),
                      ],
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
                      label: widget.title,
                      controller: _typed,
                      focusNode: _focus,
                      obscure: true,
                      onChanged: _entered,
                      onSubmitted: (value) => _take(app, value.trim()),
                    ),
                  ),
                ),
              ),
              if (!_busy)
                Positioned(
                  left: 12,
                  right: 0,
                  bottom: 32,
                  child: Column(
                    spacing: 26,
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      ?widget.server,
                      KeyCap(
                        typed.isEmpty
                            ? text('api_key.action.paste')
                            : text('presets.apply'),
                        size: KeySize.value,
                        width: 480,
                        tone: KeyTone.go,
                        onTap: _paste,
                      ),
                      if (widget.credential == 'openrouter_api_key')
                        KeyCap(
                          text('settings.openrouter_authenticate'),
                          size: KeySize.middle,
                          width: 480,
                          onTap: () {
                            app.nav.close(page: page, wash: warn);
                            app.nav.open(
                              SignInCover(
                                Provider.openrouter,
                                then: widget.then,
                              ),
                            );
                          },
                        ),
                      Row(
                        spacing: 36,
                        children: [
                          FlatWord(
                            text('settings.api_keys_guide'),
                            ink: words,
                            onTap: () => app.open(apiGuideUrl(text.locale)),
                          ),
                          if (credential?.links.firstOrNull case final link?)
                            FlatWord(
                              Uri.parse(link.url).host,
                              ink: words,
                              onTap: () => app.open(link.url),
                            ),
                        ],
                      ),
                      if (present || widget.useLocal != null)
                        Row(
                          spacing: 36,
                          children: [
                            if (widget.useLocal case final useLocal?)
                              FlatWord(
                                text('api_key.action.use_local'),
                                ink: words,
                                onTap: () {
                                  app.nav.close(page: page, wash: true);
                                  useLocal();
                                },
                              ),
                            if (present)
                              FlatWord(
                                text(
                                  _asking.about(page)
                                      ? 'model_assets.action.delete_confirm'
                                      : 'model_assets.action.delete',
                                ),
                                ink: words,
                                onTap: _delete,
                              ),
                          ],
                        ),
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
