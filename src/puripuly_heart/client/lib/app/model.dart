import 'dart:async';
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import '../core/catalog.dart';
import '../core/link.dart';
import '../core/paths.dart';
import '../core/protocol.dart';
import '../core/state.dart';
import '../covers/letter_cover.dart';
import 'choosing.dart';
import 'history.dart';
import 'links.dart';
import 'native.dart';
import 'nav.dart';
import 'needs.dart';
import 'toasts.dart';

enum Power { talk, listen, translation, captions }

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

extension AppContext on BuildContext {
  AppModel get app => getInheritedWidgetOfExactType<AppScope>()!.model;
}

final class AppModel {
  AppModel({required List<String> arguments}) : this._(settingsFile(arguments));

  AppModel._(File settings)
    : _themeFile = File('${settings.path}.theme'),
      firstRun = ValueNotifier(!settings.existsSync()) {
    newcomer = firstRun.value;
    core = CoreState(
      command: coreCommand(),
      settingsFile: settings,
      onStopped: () => unawaited(leave()),
    );
    dark = ValueNotifier(_readTheme());
    core.alerts.addListener(_alerts);
    core.launch.addListener(_launch);
    core.navigation.addListener(_navigate);
    core.phase.addListener(_phase);
    core.live.addListener(_spoken);
    nav.addListener(_moved);
    firstRun.addListener(_moved);
    window.onClose = () => unawaited(leave());
  }

  final File _themeFile;
  final window = NativeWindow();
  final nav = Nav();
  final toasts = Toasts();
  final edits = EditHistory();
  final wanted = ValueNotifier<Map<Power, bool>>(const {});
  final echo = ValueNotifier<String?>(null);
  late final live = LiveChoosing(this);
  late final _slots = [
    for (var slot = 1; slot <= 3; slot++) PresetChoosing(this, slot),
  ];
  final dashText = TextEditingController();
  final chatText = TextEditingController();
  final entryFocus = FocusNode(debugLabel: 'entry');
  late final CoreState core;
  final ValueNotifier<bool> firstRun;
  late final bool newcomer;
  late final ValueNotifier<bool> dark;
  int _navigated = 0;
  bool _letterShown = false;
  bool _leaving = false;

  Catalog get text => core.catalog.value;

  Choosing choosing(int? slot) => slot == null ? live : _slots[slot - 1];

  void start() {
    unawaited(core.link.start());
    _moved();
  }

  Future<void> leave() async {
    if (_leaving) {
      return;
    }
    _leaving = true;
    await window.retire();
    await core.link.close();
    await window.destroy();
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
  }) {
    if (reply.done) {
      return true;
    }
    final operation = reply.operation;
    if (operation == null) {
      say('operation.failed', tone: ToastTone.warn);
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
        )) {
      return false;
    }
    final message = operation.message;
    message == null
        ? say('operation.failed', tone: ToastTone.warn)
        : tell(message);
    return false;
  }

  Future<bool> run(ClientCommand command) async =>
      report(await core.run(command));

  Facts facts() {
    final presets = core.presets.value?.slots ?? const <PresetSlot>[];
    return {
      for (final key in core.settings.saved.keys) key: core.settings[key],
      if (core.captions.value case final captions? when captions.canLock)
        'captions.locked': captions.locked,
      for (final slot in presets)
        if (slot.values != null)
          'preset.${slot.slot}': {'alias': slot.alias, ...slot.values!},
    };
  }

  Future<bool> recorded(
    Future<Reply> Function() action, {
    Object? gesture,
    Place? place,
  }) async {
    final where = place ?? nav.place;
    final before = facts();
    final reply = await action();
    edits.record(where, before, facts(), gesture: gesture);
    return report(reply);
  }

  Future<bool> change(Map<String, Object?> changes, {Object? gesture}) =>
      recorded(() => core.settings.apply(changes), gesture: gesture);

  Future<void> undo() =>
      _revert(edits.takeUndo(nav.place, facts()), (edit) => edit.before);

  Future<void> redo() =>
      _revert(edits.takeRedo(nav.place, facts()), (edit) => edit.after);

  final reverted = ValueNotifier<Reversal?>(null);

  Future<void> _revert(Edit? edit, Facts Function(Edit edit) wanted) async {
    if (edit == null) {
      return;
    }
    final facts = wanted(edit);
    reverted.value = Reversal(
      identical(facts, edit.before) ? 1 : -1,
      facts.keys.toSet(),
    );
    final settings = <String, Object?>{};
    final work = <Future<Reply>>[];
    for (final MapEntry(:key, :value) in facts.entries) {
      if (key == 'captions.locked') {
        work.add(core.run(OverlayLockCommand(locked: value! as bool)));
      } else if (key.startsWith('preset.')) {
        work.add(
          _restorePreset(
            int.parse(key.substring(7)),
            (value! as Map).cast<String, Object?>(),
          ),
        );
      } else {
        settings[key] = value;
      }
    }
    if (settings.isNotEmpty) {
      work.add(core.settings.apply(settings));
    }
    for (final reply in await Future.wait(work)) {
      report(reply);
    }
  }

  PresetSlot? slot(int number) => core.presets.value?.slots
      .where((slot) => slot.slot == number)
      .firstOrNull;

  Future<Reply> _restorePreset(int number, Map<String, Object?> wanted) async {
    final now = slot(number)!;
    var reply = const Reply();
    final values = {...wanted}..remove('alias');
    if (!sameFact(values, now.values)) {
      reply = await core.link.run('presets.save', {
        'slot': number,
        'slot_revision': now.revision,
        'changes': values,
        'base': number,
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

  Future<bool> applyPreset(int number) {
    final now = slot(number)!;
    return recorded(
      () => core.run(
        PresetsApplyCommand(slot: number, slotRevision: now.revision),
      ),
    );
  }

  Future<void> power(Power power, {required bool on, bool? accept}) async {
    if (wanted.value[power] == on) {
      return;
    }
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
    dashText.clear();
    typing('');
    echo.value = said;
    final reply = await core.run(TextSubmitCommand(text: said));
    if (!report(reply)) {
      echo.value = null;
      if (dashText.text.isEmpty) {
        dashText.text = said;
      }
    }
  }

  Future<void> ask(String typed, {String? diagnosticId}) async {
    final said = typed.trim();
    if (said.isEmpty) {
      return;
    }
    chatText.clear();
    final reply = await core.run(
      ChatSendCommand(text: said, diagnosticId: diagnosticId),
    );
    if (reply.operation?.status == OperationStatus.rejected ||
        reply.operation == null) {
      if (chatText.text.isEmpty) {
        chatText.text = said;
      }
      if (reply.operation?.message != null || reply.operation == null) {
        report(reply);
      }
    }
  }

  void _spoken() => echo.value = null;

  String? _picked;
  VoidCallback? _unpick;

  bool get hasPick => _picked != null;

  void pick(String? text, VoidCallback clear) {
    _picked = text == null || text.isEmpty ? null : text;
    _unpick = clear;
  }

  void copyPick() {
    final picked = _picked;
    if (picked != null) {
      unawaited(Clipboard.setData(ClipboardData(text: picked)));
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

  void _moved() {
    if (nav.covers.isEmpty &&
        !firstRun.value &&
        (nav.place == Place.dash || nav.place == Place.chat)) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (nav.covers.isEmpty && entryFocus.context != null) {
          entryFocus.requestFocus();
        }
      });
    }
  }

  void swapOwnLanguages() => unawaited(
    recorded(
      () => core.run(
        const LanguagesSwapCommand(channel: LanguagesSwapCommandChannel.self),
      ),
    ),
  );

  final refusedPreset = ValueNotifier<int?>(null);

  void presetKey(int number) {
    if (nav.covers.isNotEmpty ||
        (nav.place != Place.dash && nav.place != Place.presets)) {
      return;
    }
    final wanted = slot(number);
    if (wanted == null || wanted.values == null) {
      refusedPreset
        ..value = null
        ..value = number;
    } else if (core.presets.value?.activeSlot != number) {
      unawaited(applyPreset(number));
    }
  }

  Future<void> useLocal(CaptureSetCommandChannel channel) async {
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
    nav.go(Place.chat);
    unawaited(
      ask(
        text('agent_chat.error_entry', {'error': error}),
        diagnosticId: diagnosticId,
      ),
    );
  }

  void open(String target) => unawaited(window.open(target));

  void _alerts() {
    for (final alert in core.alerts.value) {
      final error = alert.tone == AlertTone.error;
      final said = text.message(alert.message);
      if (error && toasts.repeated(alert, said)) {
        unawaited(core.run(AlertsDismissCommand(alert: alert.id)));
        continue;
      }
      if (!_told.add(alert.id)) {
        continue;
      }
      toasts.show(
        Toast(
          id: 'alert:${alert.id}',
          text: () => text.message(alert.message),
          tone: error ? ToastTone.warn : ToastTone.plain,
          stay: Duration(seconds: error ? 8 : 4),
          priority: 2,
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
    if (launch.founderLetter && !_letterShown) {
      _letterShown = true;
      nav.open(LetterCover());
    }
    if (launch.update case final update?) {
      toasts.show(
        Toast(
          id: 'update',
          text: () => text('update.available', {'version': update.version}),
          tone: ToastTone.hot,
          stay: const Duration(seconds: 30),
          priority: 1,
          action: () => text('update.download'),
          onAction: () => open(update.url),
          onGone: () => _dismiss(LaunchDismissCommandItem.update),
        ),
      );
    }
    if (launch.starPrompt) {
      var opened = false;
      toasts.show(
        Toast(
          id: 'star',
          text: () => text('github_star.snackbar.message'),
          stay: const Duration(seconds: 8),
          priority: 0,
          action: () => text('github_star.snackbar.action'),
          onAction: () {
            opened = true;
            open(repositoryUrl);
          },
          onGone: () =>
              _dismiss(LaunchDismissCommandItem.starPrompt, opened: opened),
        ),
      );
    }
  }

  void _dismiss(LaunchDismissCommandItem item, {bool? opened}) =>
      unawaited(core.run(LaunchDismissCommand(item: item, opened: opened)));

  void letterClosed() {
    _letterShown = false;
    _dismiss(LaunchDismissCommandItem.founderLetter);
  }

  void _navigate() {
    final wanted = core.navigation.value!;
    if (wanted.sequence == _navigated) {
      return;
    }
    _navigated = wanted.sequence;
    final section = wanted.section;
    if (section != null) {
      openSection(this, section, wanted.provider);
    }
  }

  void _phase() {
    if (core.phase.value == LinkPhase.starting && core.app.value != null) {
      wanted.value = const {};
      _navigated = 0;
      _told.clear();
      say('core.restarting', tone: ToastTone.warn);
    }
  }
}
