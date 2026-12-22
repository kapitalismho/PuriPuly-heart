import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';

import 'catalog.dart';
import 'link.dart';
import 'protocol.dart';

final class Items<T> extends ChangeNotifier {
  final _byId = <String, T>{};
  List<String> _order = [];

  int get length => _order.length;
  List<String> get ids => _order;
  T operator [](int index) => _byId[_order[index]]!;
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

final class SettingsModel extends ChangeNotifier {
  SettingsModel(this._send);

  final Future<Reply> Function(Map<String, Object?> changes) _send;
  Map<String, Object?> _saved = const {};
  final _wanted = <String, Object?>{};
  Map<String, Object?>? _next;
  Completer<Reply>? _nextReply;
  bool _sending = false;
  int? revision;
  Set<String> withheld = const {};

  bool get known => _saved.isNotEmpty;
  Map<String, Object?> get saved => _saved;

  Object? operator [](String key) =>
      _wanted.containsKey(key) ? _wanted[key] : _saved[key];

  String text(String key) => this[key] as String? ?? '';
  bool flag(String key) => this[key] as bool? ?? false;
  List<String> list(String key) =>
      (this[key] as List<Object?>? ?? const []).cast<String>();
  Map<String, Object?> map(String key) =>
      (this[key] as Map<Object?, Object?>? ?? const {}).cast<String, Object?>();
  double number(String key) => (this[key] as num? ?? 0).toDouble();

  void receive(SettingsState state, Map<String, Object?> values) {
    revision = state.revision;
    withheld = state.withheld.toSet();
    _saved = values;
    notifyListeners();
  }

  void restore(Map<String, Object?> values) {
    if (!known) {
      _saved = values;
      notifyListeners();
    }
  }

  Future<Reply> apply(Map<String, Object?> changes) {
    _wanted.addAll(changes);
    notifyListeners();
    if (_sending) {
      (_next ??= {}).addAll(changes);
      return (_nextReply ??= Completer()).future;
    }
    return _run(changes);
  }

  Future<Reply> _run(Map<String, Object?> changes) async {
    _sending = true;
    final reply = await _send(changes);
    _sending = false;
    for (final key in changes.keys) {
      if (!(_next?.containsKey(key) ?? false)) {
        _wanted.remove(key);
      }
    }
    notifyListeners();
    final next = _next;
    if (next != null) {
      final waiting = _nextReply!;
      _next = null;
      _nextReply = null;
      unawaited(_run(next).then(waiting.complete));
    }
    return reply;
  }
}

typedef Saved = ({
  Map<String, Object?> settings,
  List<PresetSlot> presets,
});

final class CoreState {
  CoreState({
    required List<String> command,
    required File settingsFile,
    required void Function() onStopped,
  }) : _cache = File('${settingsFile.path}.window') {
    link = CoreLink(
      command: command,
      settings: settingsFile,
      onState: _receive,
      onLevels: (value) => levels.value = value,
      onPhase: (value) => phase.value = value,
      onStopped: onStopped,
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
  final operations = Items<Operation>();
  late final SettingsModel settings = SettingsModel(
    (changes) => link.run('settings.apply', {
      'changes': changes,
    }, revision: () => settings.revision),
  );

  FieldRule? rule(String field) => choices.value?.fields[field];

  Option? chosen(String field) {
    final value = settings[field];
    return rule(
      field,
    )?.options?.where((option) => option.value == value).firstOrNull;
  }

  Credential? credential(String id) => credentials.value?.entries
      .where((entry) => entry.id == id)
      .firstOrNull;

  ModelEntry? model(String id) =>
      models.value?.entries.where((entry) => entry.id == id).firstOrNull;

  Future<Reply> run(
    ClientCommand command, {
    void Function(String id)? started,
  }) => link.run(command.name, command.arguments, started: started);

  Saved snapshot() => (
    settings: settings.saved,
    presets: presets.value?.slots ?? const [],
  );

  void _receive(Map<String, Object?> json) {
    final update = StateUpdate.fromJson(json);
    final sections = update.sections;
    _put(app, sections.app);
    _put(choices, sections.choices);
    if (sections.settings case final value?) {
      final raw = ((json['sections'] as Map)['settings'] as Map)['values'];
      settings.receive(value, (raw as Map).cast<String, Object?>());
      final locale = settings.text('locale');
      if (Catalog.resolveLocale(locale) != catalog.value.locale) {
        catalog.value = Catalog(locale);
      }
      _keep();
    }
    _put(dashboard, sections.dashboard);
    _put(notices, sections.notices);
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
    _put(live, sections.live);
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
    if (update.collections.operations case final value?) {
      operations.update(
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
