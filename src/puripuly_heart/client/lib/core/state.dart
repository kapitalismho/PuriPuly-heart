import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';

import 'catalog.dart';
import 'journal.dart';
import 'link.dart';
import 'protocol.dart';

final class Items<T> extends ChangeNotifier {
  final _byId = <String, T>{};
  List<String> _order = [];

  List<String> get ids => _order;
  T? find(String id) => _byId[id];
  Iterable<T> get values => _order.map((id) => _byId[id]!);

  void update({
    required bool reset,
    required List<String> drop,
    required Map<String, T> put,
    required List<String>? order,
  }) {
    if (reset) {
      _byId.clear();
      _order = [];
    }
    if (drop.isNotEmpty) {
      drop.forEach(_byId.remove);
      final gone = drop.toSet();
      _order = [
        for (final id in _order)
          if (!gone.contains(id)) id,
      ];
    }
    final fresh = [
      for (final id in put.keys)
        if (!_byId.containsKey(id)) id,
    ];
    _byId.addAll(put);
    _order = order ?? [..._order, ...fresh];
    notifyListeners();
  }
}

typedef _Waiting = ({
  Map<String, Object?> changes,
  int asked,
  Completer<Reply> reply,
});

final class SettingsModel extends ChangeNotifier {
  SettingsModel(this._send, this._preview);

  static const _applied = {
    'recognition.self',
    'recognition.peer',
    'stt.cloud_free_tier_providers',
    'stt.speaker_diarization',
    'stt.gpu_device_id',
    'translation.selection',
    'translation.connection',
    'translation.gpu_device_id',
    'prompt.text',
  };

  final Future<Reply> Function(Map<String, Object?> changes) _send;
  final Future<Reply> Function(Map<String, Object?> changes) _preview;
  bool Function() holds = () => false;
  Map<String, Object?> _saved = const {};
  final _held = <String, Object?>{};
  Map<String, Object?> _shown = const {};
  Map<String, FieldRule>? _rules;
  int _looks = 0;
  final _wanted = <String, Object?>{};
  final _asked = <String, int>{};
  int _clock = 0;
  List<_Waiting> _queue = [];
  int _sending = 0;
  int? revision;
  Set<String> withheld = const {};

  bool get known => _saved.isNotEmpty;
  Map<String, Object?> get saved => _saved;

  bool get holding => _held.isNotEmpty;
  FieldRule? rule(String key) => _rules?[key];

  Object? operator [](String key) => _wanted.containsKey(key)
      ? _wanted[key]
      : _shown.containsKey(key)
      ? _shown[key]
      : _saved[key];

  bool get loaded => revision != null;
  bool get changing => _wanted.isNotEmpty;
  bool pending(String key) => _wanted.containsKey(key);

  String text(String key) => this[key] as String? ?? '';
  bool flag(String key) => this[key] as bool? ?? false;
  List<String> list(String key) =>
      (this[key] as List<Object?>? ?? const []).cast<String>();
  Map<String, Object?> map(String key) =>
      (this[key] as Map<Object?, Object?>? ?? const {}).cast<String, Object?>();
  double number(String key) => (this[key] as num? ?? 0).toDouble();

  void receive(SettingsState state) {
    revision = state.revision;
    withheld = state.withheld.toSet();
    _saved = state.values.raw;
    notifyListeners();
    review();
  }

  void review() {
    if (holding) {
      unawaited(_look());
    }
  }

  void pretend(Map<String, Object?> values) {
    _shown = values;
    notifyListeners();
  }

  void restore(Map<String, Object?> values) {
    if (!known) {
      _saved = values;
      notifyListeners();
    }
  }

  Future<Reply> apply(Map<String, Object?> changes) async {
    final held = {
      if (holds())
        for (final MapEntry(:key, :value) in changes.entries)
          if (_applied.contains(key)) key: value,
    };
    final rest = {...changes}..removeWhere((key, _) => held.containsKey(key));
    final replies = await Future.wait([
      if (held.isNotEmpty) _hold(held),
      if (rest.isNotEmpty || held.isEmpty) _apply(rest),
    ]);
    return replies.firstWhere(
      (reply) => !reply.done,
      orElse: () => replies.last,
    );
  }

  Future<Reply> _hold(Map<String, Object?> changes) async {
    final before = {..._held};
    _held.addAll(changes);
    _want(changes);
    final reply = await _look();
    if (!reply.done) {
      for (final MapEntry(:key, :value) in changes.entries) {
        if (_wanted[key] == value) {
          _wanted.remove(key);
        }
        if (_held[key] == value) {
          before.containsKey(key)
              ? _held[key] = before[key]
              : _held.remove(key);
        }
      }
      notifyListeners();
      review();
    }
    return reply;
  }

  Future<Reply> _look() async {
    final look = ++_looks;
    final held = {..._held};
    final reply = await _preview(held);
    final result = reply.result;
    if (look == _looks && result != null && holding) {
      _shown = (result['values']! as Map).cast<String, Object?>();
      _rules = ChoicesState.fromJson(
        (result['choices']! as Map).cast<String, Object?>(),
      ).fields;
      _wanted.removeWhere((key, value) => held[key] == value);
      notifyListeners();
    }
    return reply;
  }

  Future<Reply> settle() async {
    final held = {..._held};
    _held.clear();
    _looks++;
    final reply = await _apply(held);
    if (!holding) {
      _shown = const {};
      _rules = null;
      notifyListeners();
    }
    return reply;
  }

  void _want(Map<String, Object?> changes) {
    _clock++;
    for (final MapEntry(:key, :value) in changes.entries) {
      _wanted[key] = value;
      _asked[key] = _clock;
    }
    notifyListeners();
  }

  Future<Reply> _apply(Map<String, Object?> changes) {
    _want(changes);
    if (_sending == 0) {
      return _run(changes, _clock);
    }
    final last = _queue.lastOrNull;
    final again =
        last != null && setEquals({...last.changes.keys}, {...changes.keys});
    final waiting = (
      changes: changes,
      asked: _clock,
      reply: again ? last.reply : Completer<Reply>(),
    );
    again ? _queue.last = waiting : _queue.add(waiting);
    return waiting.reply.future;
  }

  Future<Reply> _run(Map<String, Object?> changes, int asked) async {
    _sending++;
    final reply = await _send(changes);
    _sending--;
    for (final key in changes.keys) {
      if (_asked[key]! <= asked) {
        _wanted.remove(key);
      }
    }
    notifyListeners();
    if (_sending == 0) {
      flush();
    }
    return reply;
  }

  void flush() {
    final queue = _queue;
    _queue = [];
    for (final (:changes, :asked, :reply) in queue) {
      unawaited(_run(changes, asked).then(reply.complete));
    }
  }
}

final class CoreState {
  CoreState({
    required List<String> command,
    required File settingsFile,
    bool panel = false,
    required void Function() onStopped,
  }) : _cache = File('${settingsFile.path}.window') {
    journal = Journal(settingsFile.parent);
    link = CoreLink(
      panel: panel,
      command: command,
      settings: settingsFile,
      onState: _receive,
      onLevels: (value) => levels.value = value,
      onPhase: _enter,
      onStopped: onStopped,
      onNoise: (text) => journal.write('[core] $text'),
    );
    _remember();
  }

  static const _remembered = [
    'locale',
    'languages.source',
    'languages.secondary_source',
    'languages.target',
    'languages.secondary_target',
    'languages.peer_source',
    'languages.peer_target',
  ];

  final File _cache;
  String? _cached;
  late final Journal journal;
  late final CoreLink link;
  final phase = ValueNotifier(LinkPhase.starting);
  final app = ValueNotifier<AppState?>(null);
  final dashboard = ValueNotifier<DashboardState?>(null);
  final notices = ValueNotifier<List<Notice>>(const []);
  final alerts = ValueNotifier<List<Alert>>(const []);
  final choices = ValueNotifier<ChoicesState?>(null);
  final presets = ValueNotifier<PresetsState?>(null);
  final models = ValueNotifier<ModelsState?>(null);
  final extensions = ValueNotifier<ExtensionsState?>(null);
  final credentials = ValueNotifier<CredentialsState?>(null);
  final accounts = ValueNotifier<AccountsState?>(null);
  final photo = ValueNotifier<PhotoState?>(null);
  final captions = ValueNotifier<CaptionsState?>(null);
  final voiceControl = ValueNotifier<VoiceControlState?>(null);
  final directLink = ValueNotifier<DirectLinkState?>(null);
  final osc = ValueNotifier<OscState?>(null);
  final consent = ValueNotifier<ConsentState?>(null);
  final launch = ValueNotifier<LaunchState?>(null);
  final navigation = ValueNotifier<NavigationState?>(null);
  final live = ValueNotifier<LiveState?>(null);
  final chat = ValueNotifier<ChatState?>(null);
  final levels = ValueNotifier<Levels?>(null);
  final catalog = ValueNotifier(Catalog(Platform.localeName));
  final conversation = Items<ConversationEntry>();
  final chatMessages = Items<ChatMessage>();
  late final SettingsModel settings = SettingsModel(
    (changes) => _ask('settings.apply', {
      'changes': changes,
    }, revision: () => settings.revision),
    (changes) => _ask('settings.preview', {'changes': changes}),
  );
  bool rehearsing = false;

  Future<Reply> _ask(
    String name,
    Map<String, Object?> arguments, {
    int? Function()? revision,
    void Function(String id)? started,
  }) => rehearsing
      ? Future.value(Reply.rehearsed)
      : link.run(name, arguments, revision: revision, started: started);

  FieldRule? rule(String field) =>
      settings.rule(field) ?? choices.value?.fields[field];

  Option? chosen(String field) {
    final value = settings[field];
    return rule(field)?.options
        ?.where((option) => option.value == value)
        .firstOrNull;
  }

  Credential? credential(String id) =>
      credentials.value?.entries.where((entry) => entry.id == id).firstOrNull;

  ModelEntry? model(String id) =>
      models.value?.entries.where((entry) => entry.id == id).firstOrNull;

  Future<Reply> run(
    ClientCommand command, {
    void Function(String id)? started,
  }) => send(command.name, command.arguments, started: started);

  Future<Reply> send(
    String name,
    Map<String, Object?> arguments, {
    void Function(String id)? started,
  }) {
    settings.flush();
    return _ask(
      name,
      arguments,
      revision: () => settings.revision,
      started: started,
    );
  }

  void _enter(LinkPhase value) {
    if (value == LinkPhase.starting || value == LinkPhase.failed) {
      dashboard.value = null;
      notices.value = const [];
      live.value = null;
      captions.value = null;
      voiceControl.value = null;
      directLink.value = null;
    }
    phase.value = value;
  }

  void _receive(Map<String, Object?> json) {
    final update = StateUpdate.fromJson(json);
    final sections = update.sections;
    _put(app, sections.app);
    _put(choices, sections.choices);
    if (update.parts?.choices case final part?) {
      final held = choices.value!;
      choices.value = ChoicesState(
        checked: part.checked ?? held.checked,
        fields: part.fields == null
            ? held.fields
            : {...held.fields, ...part.fields!},
        calibration: part.calibration ?? held.calibration,
        gpuDiscovered: part.gpuDiscovered ?? held.gpuDiscovered,
        recentLanguages: part.recentLanguages ?? held.recentLanguages,
      );
    }
    if (sections.settings case final value?) {
      settings.receive(value);
      final locale = settings.text('locale');
      if (Catalog.resolveLocale(locale) != catalog.value.locale) {
        catalog.value = Catalog(locale);
      }
      if (!link.panel) _keep();
    } else if (sections.choices != null ||
        update.parts?.choices != null ||
        sections.credentials != null ||
        sections.accounts != null) {
      settings.review();
    }
    _put(dashboard, sections.dashboard);
    _put(notices, sections.notices);
    _put(live, sections.live);
    _put(alerts, sections.alerts);
    _put(presets, sections.presets);
    _put(models, sections.models);
    _put(extensions, sections.extensions);
    _put(credentials, sections.credentials);
    _put(accounts, sections.accounts);
    _put(photo, sections.photo);
    _put(captions, sections.captions);
    _put(voiceControl, sections.voiceControl);
    _put(directLink, sections.directLink);
    _put(osc, sections.osc);
    _put(consent, sections.consent);
    _put(launch, sections.launch);
    _put(navigation, sections.navigation);
    _put(chat, sections.chat);
    if (update.collections.conversation case final value?) {
      conversation.update(
        reset: value.reset,
        drop: value.drop,
        put: {for (final item in value.put) item.id: item},
        order: value.order,
      );
    }
    if (update.collections.chatMessages case final value?) {
      chatMessages.update(
        reset: value.reset,
        drop: value.drop,
        put: {for (final item in value.put) item.id: item},
        order: value.order,
      );
    }
  }

  static void _put<T>(ValueNotifier<T> target, T? value) {
    if (value != null) {
      target.value = value;
    }
  }

  void _remember() {
    try {
      final text = _cache.readAsStringSync();
      final values = (jsonDecode(text) as Map).cast<String, Object?>();
      _cached = text;
      settings.restore(values);
      catalog.value = Catalog(values['locale'] as String?);
    } on FileSystemException {
      return;
    } on FormatException {
      return;
    }
  }

  void _keep() {
    final text = jsonEncode({
      for (final key in _remembered) key: settings.saved[key],
    });
    if (text == _cached) {
      return;
    }
    _cached = text;
    unawaited(
      _cache
          .writeAsString(text)
          .then<void>((_) {})
          .catchError((_) {}, test: (error) => error is FileSystemException),
    );
  }
}
