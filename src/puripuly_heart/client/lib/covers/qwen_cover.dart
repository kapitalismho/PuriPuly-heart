import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/links.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../app/stage.dart';
import '../core/link.dart';
import '../core/protocol.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/kit.dart';
import '../ui/tokens.dart';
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
  String? _problem;
  String _shownHost = '';

  late final AppModel _app = context.app;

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
    final region = widget.page.region;
    if (region != null && region != _region) {
      unawaited(_app.change({'translation.qwen.region': region}));
    }
  }

  @override
  void dispose() {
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

  Future<void> _choose(String region) async {
    if (region == _region || _work == KeyWork.verifying) {
      return;
    }
    setState(() {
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
    final typed = host
        ? draft != _shownHost && draft.isNotEmpty
        : draft.isNotEmpty;
    final value = typed
        ? draft
        : (await Clipboard.getData(Clipboard.kTextPlain))?.text?.trim() ?? '';
    if (value.isEmpty) {
      (host ? _shakeHost : _shakeKey).value++;
      return;
    }
    await _take(value, host: host);
  }

  Future<void> _take(String value, {required bool host}) async {
    if (!mounted || _work == KeyWork.verifying) {
      return;
    }
    final address = qwenHost(value);
    final web = value.contains('.') || value.contains('/');
    if (host && value.isEmpty) {
      await _saveHost(_region, '');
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
    setState(() {
      _work = KeyWork.verifying;
      _problem = null;
    });
    _finish(
      await _app.core.run(
        CredentialsSetCommand(
          credential: 'alibaba_api_key_$_region',
          value: value,
        ),
      ),
    );
  }

  Future<void> _saveHost(String region, String host) async {
    final before = _app.facts();
    final present =
        _app.core.credential('alibaba_api_key_$region')?.present ?? false;
    setState(() {
      _problem = null;
      _work = present ? KeyWork.verifying : KeyWork.idle;
    });
    final reply = await _app.core.settings.apply({
      'translation.qwen.region': region,
      'translation.qwen.api_host': host,
    });
    _app.edits.record(_app.nav.place, before, _app.facts());
    if (!mounted) {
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
    final credential = _credential;
    final failed = credential?.verification == CredentialVerification.failed;
    setState(() {
      _work = failed ? KeyWork.idle : KeyWork.verified;
      _problem = failed
          ? credential?.message == null
                ? _app.text('api_key.status.error')
                : _app.text.message(credential!.message!)
          : null;
    });
    if (!failed) {
      _done();
    }
  }

  void _finish(Reply reply) {
    if (!mounted) {
      return;
    }
    final status = reply.operation?.status;
    if (status != OperationStatus.applied && status != OperationStatus.noop) {
      setState(() {
        _work = KeyWork.idle;
        _problem = replyProblem(_app, reply);
      });
      _shakeKey.value++;
      return;
    }
    setState(() {
      _work = KeyWork.verified;
      _key.clear();
    });
    _keyFocus.unfocus();
    _done();
  }

  void _done() {
    final then = widget.page.then;
    if (then == null) {
      return;
    }
    Timer(const Duration(milliseconds: 700), () {
      if (mounted && CoverScope.isOpen(context)) {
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
    final present = _credential?.present ?? false;
    final hostDraft = _host.text.trim() != _shownHost && _host.text.isNotEmpty;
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
                              onTap: () {
                                app.nav.close(page: widget.page);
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
            field: LabelField(
              label: text('settings.section.api_keys'),
              controller: _key,
              focusNode: _keyFocus,
              obscure: true,
              saved: present,
              onSubmitted: (value) => _take(value.trim(), host: false),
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
              child: _problem != null
                  ? Align(
                      alignment: Alignment.centerLeft,
                      child: FitText(
                        _problem!,
                        size: 32,
                        lines: 2,
                        height: 1.2,
                        color: tones.primary,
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
                            child: InkFade(
                              color: _work == KeyWork.verified
                                  ? tones.on
                                  : tones.label,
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
