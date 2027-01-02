import 'dart:async';
import 'dart:convert';
import 'dart:io';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import '../core/catalog.dart';
import '../core/link.dart';
import '../core/paths.dart';
import '../core/protocol.dart';
import '../core/state.dart';
import '../covers/letter_cover.dart';
import '../ui/fonts.dart';
import '../ui/press.dart';
import 'choosing.dart';
import 'graphics.dart';
import 'history.dart';
import 'links.dart';
import 'native.dart';
import 'nav.dart';
import 'needs.dart';
import 'preview.dart';
import 'toasts.dart';

enum Power { talk, listen, translation, captions }

enum Intro { newcomer, returning }

final class Reversal {
  const Reversal(this.direction, this.keys);

  final int direction;
  final Set<String> keys;
}

class AppScope extends InheritedWidget {
  const AppScope({super.key, required this.model, required super.child});

  final AppModel model;

  @override
  bool updateShouldNotify(AppScope oldWidget) => model != oldWidget.model;
}

extension LiveTurns on LiveState {
  LiveTurn? get turn => switch (latest) {
    LiveStateLatest.self => self,
    LiveStateLatest.peer => peer,
    null => null,
  };
}

extension PresetState on PresetSlot {
  bool get running => active && state == PresetSlotState.running;
}

extension AppContext on BuildContext {
  AppModel get app => getInheritedWidgetOfExactType<AppScope>()!.model;
}

final class AppModel {
  AppModel({required List<String> arguments})
    : this._(
        settingsFile(arguments),
        panel: arguments.firstOrNull == 'run-dashboard',
        previews: arguments.contains('--debug-ui-preview'),
      );

  AppModel._(File settings, {required bool previews, required this.panel})
    : _themeFile = File('${settings.path}.theme'),
      _newcomer = File('${settings.path}.first-run'),
      _introduced = File('${settings.path}.intro'),
      _photoGuide = File('${settings.path}.photo-guide') {
    newcomer = !panel && (_newcomer.existsSync() || _untouched(settings));
    photoGuideSeen = ValueNotifier(_photoGuide.existsSync());
    setupOnPc.value = panel && _newcomer.existsSync();
    if (newcomer) {
      intro.value = Intro.newcomer;
      _newcomer
        ..parent.createSync(recursive: true)
        ..writeAsStringSync('');
    }
    core = CoreState(
      panel: panel,
      command: coreCommand(),
      settingsFile: settings,
      onStopped: () => unawaited(leave()),
    );
    core.settings.holds = () => _choosing && !_leaving;
    dark = ValueNotifier(_readTheme());
    core.alerts.addListener(_alerts);
    if (!panel) {
      core.launch.addListener(_launch);
      core.navigation.addListener(_navigate);
      window.onIdle = _idle;
    }
    core.phase.addListener(_phase);
    core.live.addListener(_spoken);
    nav.addListener(_moved);
    intro.addListener(_moved);
    waiting.addListener(_moved);
    window.onClose = () => unawaited(leave());
    preview = previews ? Preview(this) : null;
  }

  String get logFolder =>
      core.app.value?.logDirectory ?? _themeFile.parent.path;

  String get failure {
    final failure = core.link.failure;
    final told = text(switch (failure?.reason) {
      'settings_damaged' => 'core.failed.settings_damaged',
      'settings_locked' => 'core.failed.settings_locked',
      'settings_unreadable' => 'core.failed.settings_unreadable',
      'missing' => 'core.failed.missing',
      _ => 'core.failed',
    });
    return failure?.diagnosticId == null
        ? told
        : '$told (${failure!.diagnosticId})';
  }

  final bool panel;
  final setupOnPc = ValueNotifier(false);
  final autoStart = ValueNotifier<bool?>(null);
  StreamSubscription<FileSystemEvent>? _changes;
  bool _settingStart = false;

  bool get canPark =>
      !_leaving &&
      !_settingStart &&
      !shut &&
      core.phase.value == LinkPhase.ready &&
      nav.covers.isEmpty &&
      !core.settings.holding &&
      !core.link.saving &&
      chatText.text.isEmpty &&
      historyText.text.isEmpty &&
      !(nav.place == Place.chat &&
          (core.chat.value?.cards.isNotEmpty ?? false));

  void _idle() {
    if (!canPark) return;
    unawaited(
      window.park({
        'config': core.link.settings.path,
        'core': core.link.command.first,
        'instance': core.app.value!.instanceId,
        'hello': jsonEncode(
          const Hello(
            protocol: protocolVersion,
            client: ClientInfo(name: 'window', version: '1'),
            attend: true,
            feeds: [],
          ).toJson(),
        ),
      }),
    );
  }

  Future<void> steamStart([bool? value]) async {
    if (_settingStart || core.rehearsing) return;
    _settingStart = true;
    try {
      if (value == null) {
        final choice = File(_startupPath);
        autoStart.value =
            await choice.exists() &&
            (await choice.readAsString()).toLowerCase() ==
                '${File(Platform.resolvedExecutable).parent.path}\\PuriPulyHeart.vrmanifest'
                    .toLowerCase();
        return;
      }
      final action = value ? 'enable-steamvr' : 'disable-steamvr';
      final child = await Process.start(Platform.resolvedExecutable, [action]);
      unawaited(child.stdout.drain<void>());
      unawaited(child.stderr.drain<void>());
      final code = await child.exitCode.timeout(
        const Duration(seconds: 8),
        onTimeout: () {
          child.kill();
          return 2;
        },
      );
      if (code == 0 || !value) autoStart.value = value;
      if (code != 0) say('steamvr.unavailable');
    } on IOException {
      if (value == null) {
        autoStart.value = false;
      } else {
        say('steamvr.unavailable');
      }
    } finally {
      _settingStart = false;
    }
  }

  void _watch() {
    _changes ??= _themeFile.parent.watch().listen((event) {
      if (event.path == _themeFile.path) {
        try {
          if (_themeFile.lengthSync() > 0) dark.value = _readTheme();
        } on FileSystemException {
          dark.value = false;
        }
      } else if (event.path == _newcomer.path && panel) {
        setupOnPc.value = _newcomer.existsSync();
      } else if (_samePath(event.path, _photoGuide.path) ||
          event is FileSystemMoveEvent &&
              event.destination != null &&
              _samePath(event.destination!, _photoGuide.path)) {
        syncPhotoGuideSeen();
      } else if (autoStart.value != null &&
          (event.path == _startupPath ||
              event is FileSystemMoveEvent &&
                  event.destination == _startupPath)) {
        unawaited(steamStart());
      }
    }, onError: (Object error) => core.journal.write('$error'));
  }

  static bool _samePath(String a, String b) {
    if (Platform.isWindows) {
      return a.replaceAll('/', '\\').toLowerCase() ==
          b.replaceAll('/', '\\').toLowerCase();
    }
    return a == b;
  }

  static final _startupPath = '${settingsFile(const []).path}.steamvr';

  final File _themeFile;
  final File _newcomer;
  final File _introduced;
  final File _photoGuide;
  final window = NativeWindow();
  final nav = Nav();
  final toasts = Toasts();
  final edits = EditHistory();
  final wanted = ValueNotifier<Map<Power, bool>>(const {});
  final echo = ValueNotifier<String?>(null);
  final trouble = ValueNotifier<Message?>(null);
  late final live = LiveChoosing(this);
  late final _slots = [
    for (var slot = 1; slot <= 3; slot++) PresetChoosing(this, slot),
  ];
  final historyText = TextEditingController();
  final chatText = TextEditingController();
  final openedKeyCards = <String>{};
  FocusNode? entryFocus;
  late final CoreState core;
  final intro = ValueNotifier<Intro?>(null);
  final waiting = ValueNotifier(true);
  late final bool newcomer;
  late final ValueNotifier<bool> photoGuideSeen;
  late final ValueNotifier<bool> dark;
  late final Preview? preview;
  bool chatNewest = true;
  bool chatOldest = true;
  bool chatGripped = false;
  int _navigated = 0;
  bool _letterShown = false;
  bool _leaving = false;
  bool _drawable = false;

  @visibleForTesting
  void markDrawableForTest() => _drawable = true;

  Catalog get text => core.catalog.value;

  bool get shut => intro.value != null || waiting.value;

  Choosing choosing(int? slot) => slot == null ? live : _slots[slot - 1];

  void start({bool resetSettings = false}) {
    if (!_drawable) {
      unawaited(_prepare());
    }
    unawaited(core.link.start(resetSettings: resetSettings));
    _moved();
  }

  Future<void> _prepare() async {
    try {
      await loadUiFonts();
      await WidgetsBinding.instance.endOfFrame;
      await graphicsReady();
    } finally {
      _drawable = true;
      _wait();
    }
  }

  Future<void> greet() async {
    if (!panel &&
        !newcomer &&
        !_introduced.existsSync() &&
        !await window.playing()) {
      intro.value = Intro.returning;
    }
  }

  void showIntro() => intro.value = Intro.returning;

  void closeIntro() {
    if (intro.value == Intro.returning && !core.rehearsing) {
      _markIntroduced();
    }
    intro.value = null;
    _wait();
    _openLetter();
  }

  void _markIntroduced() {
    try {
      _introduced.writeAsStringSync('');
    } on FileSystemException catch (error) {
      core.journal.write('$error');
    }
  }

  bool syncPhotoGuideSeen() {
    if (!photoGuideSeen.value && _photoGuide.existsSync()) {
      photoGuideSeen.value = true;
    }
    return photoGuideSeen.value;
  }

  void markPhotoGuideSeen() {
    if (core.rehearsing) {
      return;
    }
    photoGuideSeen.value = true;
    if (_photoGuide.existsSync()) {
      return;
    }
    try {
      _photoGuide
        ..parent.createSync(recursive: true)
        ..writeAsStringSync('');
    } on FileSystemException catch (error) {
      core.journal.write('$error');
    }
  }

  Future<void> leave() async {
    if (_leaving) {
      return;
    }
    _leaving = true;
    await _changes?.cancel();
    await window.retire();
    FocusManager.instance.primaryFocus?.unfocus();
    nav.go(nav.place);
    await WidgetsBinding.instance.endOfFrame.timeout(
      const Duration(milliseconds: 200),
      onTimeout: () {},
    );
    if (core.settings.holding) {
      unawaited(core.settings.settle());
    }
    core.settings.flush();
    if (core.link.saving) {
      _stopStarting();
    }
    await core.link.settled(
      Duration(seconds: core.phase.value == LinkPhase.ready ? 3 : 12),
    );
    await core.link.close();
    await window.destroy();
  }

  void _stopStarting() {
    for (final (power, channel) in const [
      (Power.talk, CaptureSetCommandChannel.self),
      (Power.listen, CaptureSetCommandChannel.peer),
    ]) {
      if (wanted.value[power] ?? false) {
        unawaited(
          core.run(CaptureSetCommand(channel: channel, enabled: false)),
        );
      }
    }
  }

  static bool _untouched(File settings) {
    try {
      return switch (jsonDecode(settings.readAsStringSync())) {
        {'state': {'main_input_hint': {'first_launch_completed': false}}} =>
          true,
        _ => false,
      };
    } on FileSystemException {
      return !settings.existsSync();
    } on FormatException {
      return false;
    }
  }

  Future<void> settleFirstRun(Map<String, Object?> languages) async {
    core.settings.restore(languages);
    while (!_leaving) {
      final reply = await core.settings.apply(languages);
      if (reply.done) {
        await _newcomer.delete();
        _markIntroduced();
        return;
      }
      if (reply.operation != null || reply.refusal != null) {
        report(reply);
        return;
      }
      await _until(core.phase, (phase) => phase != LinkPhase.failed);
    }
  }

  static Future<void> _until<T>(
    ValueListenable<T> source,
    bool Function(T value) done,
  ) {
    if (done(source.value)) {
      return Future.value();
    }
    final reached = Completer<void>();
    void check() {
      if (done(source.value)) {
        source.removeListener(check);
        reached.complete();
      }
    }

    source.addListener(check);
    return reached.future;
  }

  bool _readTheme() {
    try {
      return _themeFile.readAsStringSync().trim() == 'dark';
    } on FileSystemException {
      return false;
    }
  }

  Future<void> toggleTheme() async {
    dark.value = !dark.value;
    try {
      await _themeFile.writeAsString(dark.value ? 'dark\n' : 'light\n');
    } on FileSystemException {
      say('theme.save_failed', tone: ToastTone.warn);
    }
  }

  void say(
    String key, {
    ToastTone tone = ToastTone.plain,
    Map<String, Object?> values = const {},
  }) => toasts.show(Toast(id: key, text: () => text(key, values), tone: tone));

  void tell(Message message, {ToastTone tone = ToastTone.warn}) => toasts.show(
    Toast(
      id: message.id,
      text: () => text.message(message),
      tone: tone,
      priority: 2,
    ),
  );

  bool report(
    Reply reply, {
    VoidCallback? then,
    VoidCallback? useLocal,
    bool translate = false,
    bool warn = false,
    PressOrigin? origin,
  }) {
    final operation = reply.operation;
    if (reply.done) {
      if (operation?.message case final message?) {
        tell(
          message,
          tone: operation!.status == OperationStatus.degraded
              ? ToastTone.warn
              : ToastTone.plain,
        );
      }
      return true;
    }
    if (operation == null) {
      if (reply.refusal != null || core.phase.value == LinkPhase.ready) {
        say('operation.failed', tone: ToastTone.warn);
      }
      return false;
    }
    if (operation.status == OperationStatus.cancelled ||
        operation.status == OperationStatus.interrupted) {
      return false;
    }
    final needs = operation.needs;
    if (needs != null &&
        openNeed(
          this,
          needs,
          then: then,
          useLocal: useLocal,
          translate: translate,
          warn: warn,
          origin: origin,
        )) {
      return false;
    }
    final message = operation.message;
    message == null
        ? say('operation.failed', tone: ToastTone.warn)
        : tell(message);
    return false;
  }

  Future<bool> run(ClientCommand command) async {
    final origin = PressOrigin.current;
    return report(await core.run(command), origin: origin);
  }

  Facts facts() {
    final presets = core.presets.value;
    return {
      for (final key in core.settings.saved.keys)
        if (!core.settings.withheld.contains(key)) key: core.settings[key],
      if (core.captions.value case final captions? when captions.canLock)
        'captions.locked': captions.locked,
      if (presets != null) ...{
        _activePreset: presets.activeSlot,
        for (final slot in presets.slots)
          'preset.${slot.slot}': slot.values == null
              ? null
              : {'alias': slot.alias, ...slot.values!},
      },
    };
  }

  static const _activePreset = 'preset.active';

  Future<void> _acting = Future.value();
  int _running = 0;
  int _turn = 0;
  Set<String>? _beside;

  Future<T> _alone<T>(Future<T> Function() action) {
    final done = _acting.then((_) => action());
    _acting = done.then<void>((_) {}, onError: (_) {});
    return done;
  }

  Future<Reply> record(Future<Reply> Function() action, {Where? view}) {
    final where = view ?? nav.view;
    return _alone(() async {
      final before = facts();
      final beside = _beside = {};
      _turn++;
      _running++;
      final reply = await action();
      _running--;
      _beside = null;
      final after = facts()..removeWhere((key, _) => beside.contains(key));
      edits.record(where, before, after);
      return reply;
    });
  }

  Future<bool> recorded(Future<Reply> Function() action, {Where? view}) async {
    final origin = PressOrigin.current;
    return report(await record(action, view: view), origin: origin);
  }

  Future<Reply> save(
    Map<String, Object?> changes, {
    Object? gesture,
    Where? view,
  }) async {
    final where = view ?? nav.view;
    final before = facts();
    _beside?.addAll(changes.keys);
    final applying = core.settings.apply(changes);
    final asked = {for (final key in changes.keys) key: core.settings[key]};
    final edit = edits.record(where, before, asked, gesture: gesture);
    final alone = _running == 0;
    final turn = ++_turn;
    _running++;
    final reply = await applying;
    _running--;
    if (!reply.done) {
      edits.refuse(before, asked);
    } else if (edit != null && alone && turn == _turn) {
      edits.extend(edit, before, {
        for (final MapEntry(:key, :value) in facts().entries)
          if (!asked.containsKey(key) && !core.settings.pending(key))
            key: value,
      });
    }
    return reply;
  }

  Future<bool> change(
    Map<String, Object?> changes, {
    Object? gesture,
    Where? view,
  }) async {
    final origin = PressOrigin.current;
    return report(
      await save(changes, gesture: gesture, view: view),
      origin: origin,
    );
  }

  Future<bool> undo() {
    final view = nav.view;
    return _alone(
      () => _revert(edits.takeUndo(view, facts()), (edit) => edit.before),
    );
  }

  Future<bool> redo() {
    final view = nav.view;
    return _alone(
      () => _revert(edits.takeRedo(view, facts()), (edit) => edit.after),
    );
  }

  final reverted = ValueNotifier<Reversal?>(null);

  Future<bool> _revert(Edit? edit, Facts Function(Edit edit) wanted) async {
    if (edit == null) {
      return false;
    }
    final facts = wanted(edit);
    reverted.value = Reversal(
      identical(facts, edit.before) ? 1 : -1,
      facts.keys.toSet(),
    );
    final settings = {
      for (final MapEntry(:key, :value) in facts.entries)
        if (key != 'captions.locked' && !key.startsWith('preset.')) key: value,
    };
    if (settings.isNotEmpty) {
      unawaited(core.settings.apply(settings).then(report));
    }
    for (final MapEntry(:key, :value) in facts.entries) {
      final done = switch (key) {
        'captions.locked' => core.run(
          OverlayLockCommand(locked: value! as bool),
        ),
        _activePreset => core.run(PresetsActivateCommand(slot: value as int?)),
        _ when key.startsWith('preset.') => _restorePreset(
          int.parse(key.substring(7)),
          (value as Map?)?.cast<String, Object?>(),
        ),
        _ => null,
      };
      if (done != null) {
        report(await done);
      }
    }
    return true;
  }

  PresetSlot? slot(int number) => core.presets.value?.slots
      .where((slot) => slot.slot == number)
      .firstOrNull;

  Future<Reply> _restorePreset(int number, Map<String, Object?>? wanted) async {
    final now = slot(number)!;
    if (wanted == null) {
      return core.run(
        PresetsClearCommand(slot: number, slotRevision: now.revision),
      );
    }
    var reply = const Reply();
    final values = {...wanted}..remove('alias');
    if (!sameFact(values, now.values)) {
      reply = await core.send('presets.save', {
        'slot': number,
        'slot_revision': now.revision,
        'changes': values,
        if (now.values != null) 'base': number,
      });
      if (!reply.done) {
        return reply;
      }
    }
    if (wanted['alias'] != slot(number)!.alias) {
      reply = await core.run(
        PresetsRenameCommand(
          slot: number,
          slotRevision: slot(number)!.revision,
          alias: wanted['alias']! as String,
        ),
      );
    }
    return reply;
  }

  bool resting(PresetSlot slot) =>
      slot.running && !core.settings.holding && nextPreset.value == null;

  final nextPreset = ValueNotifier<int?>(null);
  Future<bool>? _applying;

  Future<bool> applyPreset(int number) {
    nextPreset.value = number;
    return _applying ??= _applyPresets().whenComplete(() {
      _applying = null;
      nextPreset.value = null;
    });
  }

  Future<bool> createPreset(int number) async {
    final view = nav.view;
    await settleChoices();
    return recorded(
      () => core.send('presets.save', {
        'slot': number,
        'slot_revision': slot(number)!.revision,
        'changes': const <String, Object?>{},
      }),
      view: view,
    );
  }

  Future<void> settleChoices() async {
    if (core.settings.holding) {
      report(await core.settings.settle());
    }
  }

  Future<bool> _applyPresets() async {
    await settleChoices();
    while (true) {
      final number = nextPreset.value!;
      final done = await recorded(
        () => core.run(
          PresetsApplyCommand(
            slot: number,
            slotRevision: slot(number)!.revision,
          ),
        ),
      );
      if (nextPreset.value == number) {
        return done;
      }
    }
  }

  Future<void> power(Power power, {required bool on, bool? accept}) async {
    if (wanted.value[power] == on) {
      return;
    }
    final origin = PressOrigin.current;
    wanted.value = {...wanted.value, power: on};
    final reply = await core.run(switch (power) {
      Power.talk => CaptureSetCommand(
        channel: CaptureSetCommandChannel.self,
        enabled: on,
      ),
      Power.listen => CaptureSetCommand(
        channel: CaptureSetCommandChannel.peer,
        enabled: on,
        acceptTerms: accept,
      ),
      Power.translation => TranslationSetCommand(enabled: on),
      Power.captions => OverlaySetCommand(enabled: on),
    });
    if (wanted.value[power] == on) {
      wanted.value = {...wanted.value}..remove(power);
    }
    final consent = reply.operation?.needs?.kind == NeedKind.consent;
    final channel = switch (power) {
      Power.talk => CaptureSetCommandChannel.self,
      Power.listen => CaptureSetCommandChannel.peer,
      _ => null,
    };
    final dashboard = core.dashboard.value;
    final local = switch (power) {
      Power.talk => dashboard?.talk.localAlternative ?? false,
      Power.listen => dashboard?.listen.localAlternative ?? false,
      _ => false,
    };
    report(
      reply,
      origin: origin,
      warn: true,
      translate: power == Power.translation,
      useLocal: local ? () => unawaited(useLocal(channel!)) : null,
      then: () =>
          unawaited(this.power(power, on: on, accept: consent ? true : accept)),
    );
  }

  bool _typing = false;
  DateTime _typedAt = DateTime(0);

  void typing(String text) {
    final active = text.trim().isNotEmpty;
    final now = DateTime.now();
    if (active == _typing &&
        (!active || now.difference(_typedAt) < const Duration(seconds: 1))) {
      return;
    }
    _typing = active;
    _typedAt = now;
    unawaited(core.run(TypingSetCommand(active: active)));
  }

  Future<void> submit(String typed) async {
    final said = typed.trim();
    if (said.isEmpty) {
      return;
    }
    historyText.clear();
    typing('');
    echo.value = said;
    trouble.value = null;
    final reply = await core.run(TextSubmitCommand(text: said));
    if (!report(reply)) {
      echo.value = null;
      if (historyText.text.isEmpty) {
        historyText.text = said;
      }
    }
  }

  Future<void> ask(String typed) async {
    final said = typed.trim();
    if (said.isEmpty) {
      return;
    }
    chatText.clear();
    if (!await _send(said) && chatText.text.isEmpty) {
      chatText.text = said;
    }
  }

  Future<bool> _send(String said, {String? diagnosticId}) async {
    final reply = await core.run(
      ChatSendCommand(text: said, diagnosticId: diagnosticId),
    );
    final operation = reply.operation;
    if (operation != null && operation.status != OperationStatus.rejected) {
      return true;
    }
    if (operation == null || operation.message != null) {
      report(reply);
    }
    return false;
  }

  Object? _heard;

  void _spoken() {
    final live = core.live.value;
    final turn = live?.turn;
    final heard = (
      live?.latest,
      turn?.id,
      turn?.source?.text,
      turn?.translations.firstOrNull?.text,
    );
    if (heard != _heard) {
      _heard = heard;
      echo.value = null;
      trouble.value = null;
    }
  }

  String? _picked;
  VoidCallback? _unpick;
  bool _secret = false;

  bool get hasPick => _picked != null;

  void pick(String? text, VoidCallback clear, {bool secret = false}) {
    _picked = text == null || text.isEmpty ? null : text;
    _unpick = clear;
    _secret = secret;
  }

  void copyPick() {
    final picked = _picked;
    if (picked != null) {
      if (panel && _secret) {
        say('steamvr.desktop');
        return;
      }
      unawaited(
        _secret
            ? window.copySecret(picked)
            : Clipboard.setData(ClipboardData(text: picked)),
      );
      _picked = null;
      _unpick?.call();
    }
  }

  void actOn(String action) => unawaited(
    run(
      action == 'cancel'
          ? const GemmaCancelCommand()
          : GpuActCommand(action: GpuActCommandAction.fromJson(action)),
    ),
  );

  bool get _choosing => nav.place == Place.hub || nav.place.inSettings;

  void _moved() {
    toasts
      ..covered = nav.covers.isNotEmpty
      ..introducing = shut;
    if (!_choosing && core.settings.holding) {
      unawaited(core.settings.settle().then(report));
    }
    if (nav.covers.isEmpty && !shut && nav.place == Place.chat) {
      focusEntry();
    }
  }

  void focusEntry() => WidgetsBinding.instance.addPostFrameCallback((_) {
    if (!panel && nav.covers.isEmpty) {
      entryFocus?.requestFocus();
    }
  });

  final swapping = ValueNotifier(0);

  Future<void> swapOwnLanguages() async {
    swapping.value++;
    final done = await recorded(
      () => core.run(
        const LanguagesSwapCommand(channel: LanguagesSwapCommandChannel.self),
      ),
    );
    if (done && nav.place == Place.chat) {
      toasts.show(Toast(id: 'languages.swap', text: _ownLanguages));
    }
  }

  String _ownLanguages() => const ['source', 'target']
      .map(
        (side) => ['languages.$side', 'languages.secondary_$side']
            .map(core.settings.text)
            .where((code) => code.isNotEmpty)
            .map(text.language)
            .join(' · '),
      )
      .join(' → ');

  final refusedPreset = ValueNotifier<int?>(null);

  void presetKey(int number) {
    if (nav.covers.isNotEmpty ||
        (nav.place != Place.dash && nav.place != Place.presets)) {
      return;
    }
    final wanted = slot(number);
    if (wanted == null || wanted.values == null) {
      _refuse(number);
    } else if (wanted.state == PresetSlotState.unavailable) {
      _refuse(number);
      explain(wanted);
    } else if (!resting(wanted)) {
      final active = core.presets.value?.activeSlot ?? number;
      reverted.value = Reversal(number > active ? -1 : 1, const {});
      unawaited(applyPreset(number));
    }
  }

  void _refuse(int number) => refusedPreset
    ..value = null
    ..value = number;

  void explain(PresetSlot slot) {
    final reason = slot.reasons.firstOrNull;
    reason == null ? say('presets.error.default') : tell(reason);
  }

  Future<void> useLocal(CaptureSetCommandChannel channel) async {
    await settleChoices();
    final done = await recorded(
      () => core.run(
        RecognitionUseLocalCommand(
          channel: channel == CaptureSetCommandChannel.self
              ? RecognitionUseLocalCommandChannel.self
              : RecognitionUseLocalCommandChannel.peer,
        ),
      ),
    );
    if (done) {
      await power(
        channel == CaptureSetCommandChannel.self ? Power.talk : Power.listen,
        on: true,
      );
    }
  }

  void askAbout(String error, String? diagnosticId) {
    nav.go(Place.chat, talk: Talk.puri);
    unawaited(
      _send(
        text('agent_chat.error_entry', {'error': error}),
        diagnosticId: diagnosticId,
      ),
    );
  }

  void open(String address) {
    if (Uri.tryParse(address)?.scheme == 'https') {
      if (panel) say('steamvr.browser');
      unawaited(window.open(address));
    }
  }

  void openFolder(String path) {
    if (panel) {
      say('steamvr.desktop');
    } else {
      unawaited(window.openFolder(path));
    }
  }

  void _alerts() {
    for (final alert in core.alerts.value) {
      if (!_told.add(alert.id)) {
        continue;
      }
      final error = alert.tone == AlertTone.error;
      final said = text.message(alert.message);
      if (error) {
        trouble.value = alert.message;
        if (toasts.repeated(said)) {
          unawaited(core.run(AlertsDismissCommand(alert: alert.id)));
          continue;
        }
      }
      toasts.show(
        Toast(
          id: 'alert:${alert.id}',
          text: () => text.message(alert.message),
          tone: error ? ToastTone.warn : ToastTone.plain,
          stay: Duration(seconds: error ? 8 : 4),
          priority: 2,
          background: true,
          action: error ? () => text('agent_chat.ask_puri') : null,
          onAction: () => askAbout(said, alert.diagnosticId),
          onGone: () =>
              unawaited(core.run(AlertsDismissCommand(alert: alert.id))),
        ),
      );
    }
  }

  final _told = <String>{};

  void _launch() {
    final launch = core.launch.value;
    if (launch == null) {
      return;
    }
    _openLetter();
    if (launch.update case final update?) {
      tellUpdate(
        update.version,
        update.url,
        onGone: () => _dismiss(LaunchDismissCommandItem.update),
      );
    }
    if (launch.starPrompt) {
      askStar(
        onGone: ({required opened}) =>
            _dismiss(LaunchDismissCommandItem.starPrompt, opened: opened),
      );
    }
  }

  void _openLetter() {
    if (panel) return;
    if ((core.launch.value?.founderLetter ?? false) && !_letterShown && !shut) {
      _letterShown = true;
      nav.open(LetterCover());
    }
  }

  void tellUpdate(String version, String url, {VoidCallback? onGone}) =>
      toasts.show(
        Toast(
          id: 'update',
          text: () => text('update.available', {'version': version}),
          tone: ToastTone.hot,
          stay: const Duration(seconds: 30),
          priority: 1,
          background: true,
          action: () => text('update.download'),
          onAction: () => open(url),
          onGone: onGone,
        ),
      );

  void askStar({void Function({required bool opened})? onGone}) {
    var opened = false;
    toasts.show(
      Toast(
        id: 'star',
        text: () => text('github_star.snackbar.message'),
        stay: const Duration(seconds: 8),
        priority: 0,
        background: true,
        action: () => text('github_star.snackbar.action'),
        onAction: () {
          opened = true;
          open(repositoryUrl);
        },
        onGone: () => onGone?.call(opened: opened),
      ),
    );
  }

  void _dismiss(LaunchDismissCommandItem item, {bool? opened}) =>
      unawaited(core.run(LaunchDismissCommand(item: item, opened: opened)));

  void letterClosed() {
    _letterShown = false;
    _dismiss(LaunchDismissCommandItem.founderLetter);
  }

  void _navigate() {
    if (panel) return;
    final wanted = core.navigation.value;
    if (wanted == null || waiting.value || wanted.sequence == _navigated) {
      return;
    }
    _navigated = wanted.sequence;
    final section = wanted.section;
    if (section != null) {
      openSection(this, section, wanted.provider);
    }
  }

  void _wait() {
    final waited = waiting.value;
    waiting.value =
        !_drawable ||
        core.app.value == null &&
            core.phase.value != LinkPhase.failed &&
            (waited || intro.value == null);
    if (!waited || waiting.value) {
      return;
    }
    if (intro.value == null) {
      nav.enter();
    }
    _openLetter();
    _navigate();
  }

  void _phase() {
    _wait();
    if (core.phase.value == LinkPhase.ready && !core.rehearsing) {
      _watch();
      if (!panel) unawaited(window.ready());
    }
    final starting = core.phase.value == LinkPhase.starting;
    if (core.app.value == null ||
        !starting && core.phase.value != LinkPhase.failed) {
      return;
    }
    echo.value = null;
    trouble.value = null;
    if (starting) {
      _navigated = 0;
      _told.clear();
      say('core.restarting', tone: ToastTone.warn);
    }
  }
}
