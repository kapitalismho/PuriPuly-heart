import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/links.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../app/stage.dart';
import '../app/toasts.dart';
import '../core/link.dart';
import '../core/protocol.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/kit.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'kept_field.dart';
import 'keys_cover.dart';

const _suffixes = {
  'beijing': '.cn-beijing.maas.aliyuncs.com',
  'singapore': '.ap-southeast-1.maas.aliyuncs.com',
};

final _host = RegExp(
  r'^(?:https://)?([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?)(\.[a-z0-9.-]+?)'
  r'(?:/(?:api/v1|compatible-mode/v1)?)?$',
);

(String, String)? qwenHost(String text) {
  final match = _host.firstMatch(text.trim().toLowerCase());
  if (match == null) {
    return null;
  }
  for (final MapEntry(key: region, value: suffix) in _suffixes.entries) {
    if (match[2] == suffix) {
      return (region, '${match[1]}$suffix');
    }
  }
  return null;
}

final class QwenCover extends CoverPage {
  QwenCover({this.region, this.warn = false, this.then, this.useLocal});

  final String? region;
  final bool warn;
  final VoidCallback? then;
  final VoidCallback? useLocal;

  @override
  String get name => 'qwen';

  @override
  bool get once => true;

  @override
  CoverTone get tone => warn ? CoverTone.warn : CoverTone.plain;

  @override
  Widget build(BuildContext context) => _QwenSheet(page: this);
}

class _QwenSheet extends StatefulWidget {
  const _QwenSheet({required this.page});

  final QwenCover page;

  @override
  State<_QwenSheet> createState() => _QwenSheetState();
}

class _QwenSheetState extends State<_QwenSheet>
    with SingleTickerProviderStateMixin {
  final _key = TextEditingController();
  final _host = TextEditingController();
  final _keyFocus = FocusNode();
  final _hostFocus = FocusNode();
  final _shakeKey = ValueNotifier(0);
  final _shakeHost = ValueNotifier(0);
  late final _slide = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 290),
    value: 1,
  );
  KeyWork _work = KeyWork.idle;
  bool _again = false;
  int _check = 0;
  Future<Reply>? _checking;
  String? _problem;
  String _shownHost = '';

  late final AppModel _app = context.app;

  bool get _busy => _work == KeyWork.verifying && !_again;

  String get _region {
    final region = _app.core.settings.text('translation.qwen.region');
    return region.isEmpty ? 'beijing' : region;
  }

  Credential? get _credential =>
      _app.core.credential('alibaba_api_key_$_region');

  @override
  void initState() {
    super.initState();
    _app.core.settings.addListener(_settings);
    _settings();
    WidgetsBinding.instance.addPostFrameCallback((_) => _begin());
  }

  Future<void> _begin() async {
    final region = widget.page.region;
    if (region != null && region != _region) {
      await _app.change({'translation.qwen.region': region});
    }
    if (mounted && _work == KeyWork.idle && unproven(_credential)) {
      await _checkAgain();
    }
  }

  Future<void> _checkAgain() async {
    final check = ++_check;
    setState(() {
      _work = KeyWork.verifying;
      _again = true;
    });
    final reply = await (_checking = _app.core.run(
      CredentialsVerifyCommand(credential: 'alibaba_api_key_$_region'),
    ));
    if (!mounted || check != _check) {
      return;
    }
    if (accepted(reply)) {
      setState(() => _work = KeyWork.verified);
      _done(check);
    } else {
      setState(() => _work = KeyWork.idle);
    }
  }

  @override
  void dispose() {
    final draft = _host.text.trim();
    if (draft != _shownHost) {
      scheduleMicrotask(() => _keepHost(draft));
    }
    _app.core.settings.removeListener(_settings);
    _key.dispose();
    _host.dispose();
    _keyFocus.dispose();
    _hostFocus.dispose();
    _slide.dispose();
    super.dispose();
  }

  void _settings() {
    final saved = _app.core.settings.text('translation.qwen.api_host');
    if (saved != _shownHost) {
      _shownHost = saved;
      _host.text = saved;
    }
  }

  void _delete() {
    setState(() {
      _check++;
      _work = KeyWork.idle;
      _problem = null;
    });
    unawaited(
      _app.run(CredentialsClearCommand(credential: 'alibaba_api_key_$_region')),
    );
  }

  void _keepHost(String draft) {
    final address = draft.isEmpty ? (_region, '') : qwenHost(draft);
    if (address == null) {
      _app.say('settings.qwen_api_host.invalid', tone: ToastTone.warn);
      return;
    }
    unawaited(
      _app.change({
        'translation.qwen.region': address.$1,
        'translation.qwen.api_host': address.$2,
      }),
    );
  }

  Future<void> _choose(String region) async {
    if (region == _region || _busy) {
      return;
    }
    setState(() {
      _check++;
      _problem = null;
      _work = KeyWork.idle;
      _key.clear();
    });
    unawaited(_slide.forward(from: 0));
    await _app.change({'translation.qwen.region': region});
  }

  Future<void> _paste({required bool host}) async {
    final field = host ? _host : _key;
    final draft = field.text.trim();
    final typed = host ? draft != _shownHost : draft.isNotEmpty;
    final value = typed
        ? draft
        : (await Clipboard.getData(Clipboard.kTextPlain))?.text?.trim() ?? '';
    if (value.isEmpty && !typed) {
      (host ? _shakeHost : _shakeKey).value++;
      return;
    }
    await _take(value, host: host);
  }

  Future<void> _take(String value, {required bool host}) async {
    if (!mounted || _busy) {
      return;
    }
    final address = qwenHost(value);
    final web = value.contains('.') || value.contains('/');
    if (value.isEmpty) {
      if (host) {
        await _saveHost(_region, '');
      } else {
        _shakeKey.value++;
      }
      return;
    }
    if (web && address == null || host && address == null) {
      setState(() => _problem = _app.text('settings.qwen_api_host.invalid'));
      _shakeHost.value++;
      return;
    }
    if (address != null) {
      if (address.$1 != _region) {
        unawaited(_slide.forward(from: 0));
      }
      await _saveHost(address.$1, address.$2);
      return;
    }
    final check = ++_check;
    setState(() {
      _work = KeyWork.verifying;
      _again = false;
      _problem = null;
    });
    _finish(
      await _app.core.run(
        CredentialsSetCommand(
          credential: 'alibaba_api_key_$_region',
          value: value,
        ),
      ),
      value,
      check,
    );
  }

  Future<CredentialVerification?> _checked(String credential) {
    final checked = Completer<CredentialVerification?>();
    final credentials = _app.core.credentials;
    void look() {
      final state = _app.core.credential(credential)?.verification;
      if (state != CredentialVerification.verifying) {
        credentials.removeListener(look);
        checked.complete(state);
      }
    }

    credentials.addListener(look);
    look();
    return checked.future;
  }

  Future<void> _saveHost(String region, String host) async {
    final credential = 'alibaba_api_key_$region';
    final present = _app.core.credential(credential)?.present ?? false;
    final check = ++_check;
    setState(() {
      _problem = null;
      _again = false;
      _work = present ? KeyWork.verifying : KeyWork.idle;
    });
    if (present && region == _region) {
      await _checking;
    }
    final reply = await _app.save({
      'translation.qwen.region': region,
      'translation.qwen.api_host': host,
    });
    if (!mounted || check != _check) {
      _app.report(reply);
      return;
    }
    if (!reply.done) {
      setState(() {
        _work = KeyWork.idle;
        _problem = replyProblem(_app, reply);
      });
      _shakeHost.value++;
      return;
    }
    if (!present) {
      return;
    }
    final verified =
        await _checked(credential) == CredentialVerification.verified;
    if (!mounted || check != _check) {
      return;
    }
    setState(() => _work = verified ? KeyWork.verified : KeyWork.idle);
    if (verified) {
      _done(check);
    }
  }

  void _finish(Reply reply, String value, int check) {
    if (!mounted || check != _check) {
      return;
    }
    if (!accepted(reply)) {
      setState(() {
        _work = KeyWork.idle;
        _problem = replyProblem(_app, reply);
        _key.text = reply.operation == null ? value : '';
      });
      _shakeKey.value++;
      return;
    }
    setState(() {
      _work = KeyWork.verified;
      _key.clear();
    });
    _keyFocus.unfocus();
    _done(check);
  }

  void _done(int check) {
    final then = widget.page.then;
    if (then == null) {
      return;
    }
    Timer(const Duration(milliseconds: 700), () {
      if (mounted &&
          check == _check &&
          !(_again && _key.text.isNotEmpty) &&
          CoverScope.isOpen(context)) {
        _app.nav.close(page: widget.page, wash: widget.page.warn);
        then();
      }
    });
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: Listenable.merge([
      _app.core.credentials,
      _app.core.settings,
      _key,
      _host,
    ]),
    builder: (context, _) => _build(context),
  );

  Widget _build(BuildContext context) {
    final app = _app;
    final text = app.text;
    final tones = Tones.of(context);
    final ink = Ink.of(context);
    final warn = widget.page.warn;
    final words = warn ? ink.withValues(alpha: .85) : null;
    final problem =
        _problem ??
        (_work == KeyWork.idle ? rejection(app, _credential) : null);
    final present = _credential?.present ?? false;
    final hostDraft = _host.text.trim() != _shownHost;
    return SheetBody(
      top: 28,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Row(
            crossAxisAlignment: CrossAxisAlignment.end,
            children: [
              const Enter(
                kind: EnterKind.item,
                child: FitText('Qwen', size: 132, height: 1.15),
              ),
              const SizedBox(width: 40),
              Expanded(
                child: Align(
                  alignment: Alignment.centerRight,
                  child: Padding(
                    padding: const EdgeInsets.only(bottom: 26),
                    child: Row(
                      mainAxisAlignment: MainAxisAlignment.end,
                      children: [
                        if (widget.page.useLocal case final useLocal?) ...[
                          Flexible(
                            child: FlatWord(
                              text('api_key.action.use_local'),
                              size: 28,
                              ink: words,
                              onTap: () {
                                app.nav.close(page: widget.page, wash: warn);
                                useLocal();
                              },
                            ),
                          ),
                          const SizedBox(width: 40),
                        ],
                        Flexible(
                          child: FlatWord(
                            text('settings.api_keys_guide'),
                            size: 28,
                            ink: words,
                            onTap: () => app.open(apiGuideUrl(text.locale)),
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 26),
          Row(
            children: [
              for (final region in _suffixes.keys) ...[
                if (region != 'beijing') const SizedBox(width: 20),
                Expanded(
                  child: KeyCap(
                    text('region.$region'),
                    size: KeySize.value,
                    on: region == _region,
                    onTap: () => _choose(region),
                  ),
                ),
              ],
            ],
          ),
          const SizedBox(height: 60),
          _line(
            shake: _shakeKey,
            order: 0,
            field: KeptField(
              key: ValueKey(_region),
              label: text('api_key.label'),
              controller: _key,
              focusNode: _keyFocus,
              obscure: true,
              kept: present && _key.text.isEmpty,
              onReveal: () => revealKey(app, 'alibaba_api_key_$_region'),
              onSubmitted: (value) => _take(value.trim(), host: false),
              onDelete: _delete,
            ),
            action: _key.text.isEmpty
                ? text('api_key.action.paste')
                : text('presets.apply'),
            onTap: () => _paste(host: false),
          ),
          _line(
            shake: _shakeHost,
            order: 1,
            field: LabelField(
              label: text('settings.qwen_api_host.optional'),
              controller: _host,
              focusNode: _hostFocus,
              onSubmitted: (value) => _take(value.trim(), host: true),
            ),
            action: hostDraft
                ? text('presets.apply')
                : text('api_key.action.paste'),
            onTap: () => _paste(host: true),
          ),
          SizedBox(
            height: 90,
            child: Padding(
              padding: const EdgeInsets.fromLTRB(14, 10, 14, 0),
              child: problem != null
                  ? Align(
                      alignment: Alignment.centerLeft,
                      child: FitText(
                        problem,
                        size: 32,
                        lines: 2,
                        height: 1.2,
                        color: warn ? ink : tones.primary,
                      ),
                    )
                  : Row(
                      children: [
                        for (final section in const ['stt', 'translation']) ...[
                          if (section != 'stt') const SizedBox(width: 56),
                          Mark(
                            key: ValueKey('$section$_region'),
                            on: _work != KeyWork.idle,
                            slow: _work == KeyWork.verifying,
                            color: warn ? ink.withValues(alpha: .34) : null,
                            child: InkFade(
                              color: _work == KeyWork.verified
                                  ? ink
                                  : words ?? tones.label,
                              child: FitText(
                                text('settings.section.$section'),
                                size: 44,
                                height: 1.15,
                              ),
                            ),
                          ),
                        ],
                      ],
                    ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _line({
    required ValueNotifier<int> shake,
    required int order,
    required Widget field,
    required String action,
    required VoidCallback onTap,
  }) => AnimatedBuilder(
    animation: _slide,
    builder: (context, child) {
      final t = Curve$.back.transform(
        ((_slide.value * 290 - order * 50) / 240).clamp(0, 1),
      );
      return Opacity(
        opacity: t.clamp(0, 1),
        child: Transform.translate(
          offset: Offset(0, 14 * (1 - t)),
          child: child,
        ),
      );
    },
    child: Padding(
      padding: const EdgeInsets.only(bottom: 34),
      child: ShakeOn(
        signal: shake,
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Expanded(child: field),
            const SizedBox(width: 20),
            SizedBox(
              width: 236,
              child: KeyCap(
                action,
                size: KeySize.value,
                height: 96,
                textSize: 32,
                tone: KeyTone.go,
                onTap: onTap,
              ),
            ),
          ],
        ),
      ),
    ),
  );
}
