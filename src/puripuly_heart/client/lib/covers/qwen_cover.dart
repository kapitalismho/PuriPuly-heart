import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../core/link.dart';
import '../ui/kit.dart';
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
  bool get keepsPlainStart => true;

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

class _QwenSheetState extends State<_QwenSheet> {
  static const _regionField = 'translation.qwen.region';
  static const _hostField = 'translation.qwen.api_host';

  final _server = GlobalKey();
  final _text = TextEditingController();
  late final AppModel _app = context.app;
  late String _region = widget.page.region ?? _savedRegion;
  Future<Reply>? _checking;
  String? _problem;
  String _shown = '';

  String get _savedRegion {
    final region = _app.core.settings.text(_regionField);
    return region.isEmpty ? _suffixes.keys.first : region;
  }

  @override
  void initState() {
    super.initState();
    _app.core.settings.addListener(_changed);
    _changed();
    if (_region != _savedRegion) {
      unawaited(_app.change({_regionField: _region}));
    }
  }

  @override
  void dispose() {
    final draft = _text.text.trim();
    if (draft != _shown) {
      scheduleMicrotask(() => unawaited(_save(draft)));
    }
    _app.core.settings.removeListener(_changed);
    _text.dispose();
    super.dispose();
  }

  void _changed() {
    final host = _app.core.settings.text(_hostField);
    final region = _savedRegion;
    if (host != _shown) {
      _shown = host;
      _text.text = host;
    }
    if (region != _region && _app.core.settings.known) {
      setState(() => _region = region);
    }
  }

  Future<void> _choose(String region) async {
    if (region != _region) {
      setState(() => _problem = null);
      await _app.change({_regionField: region});
    }
  }

  Future<String?> _save(String draft) async {
    final address = draft.isEmpty ? (_region, '') : qwenHost(draft);
    if (address == null) {
      return _app.text('settings.qwen_api_host.invalid');
    }
    await _checking;
    final reply = await _app.save({
      _regionField: address.$1,
      _hostField: address.$2,
    });
    if (!mounted) {
      _app.report(reply);
      return null;
    }
    return reply.done ? null : replyProblem(_app, reply);
  }

  Future<String?>? _address(String value) =>
      value.contains('.') || value.contains('/') ? _save(value) : null;

  Future<void> _write(String value) async {
    final draft = value.trim();
    if (draft == _shown) {
      setState(() => _problem = null);
      return;
    }
    final problem = await _save(draft);
    if (mounted) {
      setState(() => _problem = problem);
      if (problem != null) {
        CoverScope.of(context).shake.value++;
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final page = widget.page;
    final credential = 'alibaba_api_key_$_region';
    return KeySheet(
      key: ValueKey(credential),
      page: page,
      credential: credential,
      title: 'Qwen',
      warn: page.warn,
      then: page.then,
      useLocal: page.useLocal,
      problem: _problem,
      onOther: _address,
      onChecking: (check) => _checking = check,
      server: KeyedSubtree(key: _server, child: _where(context)),
    );
  }

  Widget _where(BuildContext context) => SizedBox(
    height: 92,
    child: Row(
      children: [
        for (final region in _suffixes.keys) ...[
          SizedBox(
            width: 230,
            child: KeyCap(
              _app.text('region.$region'),
              size: KeySize.middle,
              on: region == _region,
              onTap: () => _choose(region),
            ),
          ),
          const SizedBox(width: 20),
        ],
        Expanded(
          child: LabelField(
            label: _app.text('settings.qwen_api_host.optional'),
            controller: _text,
            height: 92,
            onSubmitted: _write,
            onLeft: _write,
          ),
        ),
      ],
    ),
  );
}
