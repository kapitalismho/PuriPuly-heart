import 'package:flutter/gestures.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import '../ui/entry_menu.dart';
import '../ui/press.dart';
import 'model.dart';
import 'nav.dart';

final class AppKeys {
  AppKeys(this.app);

  final AppModel app;
  EditableTextState? _unwritten;

  void attach() {
    FocusManager.instance.addEarlyKeyEventHandler(_key);
    GestureBinding.instance.pointerRouter.addGlobalRoute(_pointer);
  }

  void detach() {
    FocusManager.instance.removeEarlyKeyEventHandler(_key);
    GestureBinding.instance.pointerRouter.removeGlobalRoute(_pointer);
  }

  void _pointer(PointerEvent event) {
    if (event is! PointerDownEvent || app.shut) {
      return;
    }
    if (event.buttons & kBackMouseButton != 0) {
      app.nav.back();
    } else if (event.buttons & kForwardMouseButton != 0) {
      app.nav.forward();
    }
  }

  static EditableTextState? get _field {
    final context = FocusManager.instance.primaryFocus?.context;
    return context?.findAncestorStateOfType<EditableTextState>();
  }

  KeyEventResult _key(KeyEvent event) {
    if (event is KeyUpEvent || app.shut) {
      return KeyEventResult.ignored;
    }
    final field = _field;
    if (field != null && field.textEditingValue.composing.isValid) {
      return KeyEventResult.ignored;
    }
    if (event.logicalKey == LogicalKeyboardKey.escape && EntryMenu.dismiss()) {
      return KeyEventResult.handled;
    }
    final action = _action(event, field);
    if (action == null) {
      return KeyEventResult.ignored;
    }
    if (event is KeyDownEvent ||
        app.nav.covers.isNotEmpty &&
            !HardwareKeyboard.instance.isAltPressed &&
            _way(event.logicalKey) != null) {
      action();
    }
    return KeyEventResult.handled;
  }

  static LogicalKeyboardKey _letter(KeyEvent event) {
    final key = event.logicalKey;
    if (key.keyId < 0x80) {
      return key;
    }
    return switch (event.physicalKey) {
      PhysicalKeyboardKey.keyC => LogicalKeyboardKey.keyC,
      PhysicalKeyboardKey.keyY => LogicalKeyboardKey.keyY,
      PhysicalKeyboardKey.keyZ => LogicalKeyboardKey.keyZ,
      PhysicalKeyboardKey.comma => LogicalKeyboardKey.comma,
      _ => key,
    };
  }

  static Offset? _way(LogicalKeyboardKey key) => switch (key) {
    LogicalKeyboardKey.arrowLeft => const Offset(-1, 0),
    LogicalKeyboardKey.arrowRight => const Offset(1, 0),
    LogicalKeyboardKey.arrowUp => const Offset(0, -1),
    LogicalKeyboardKey.arrowDown => const Offset(0, 1),
    _ => null,
  };

  VoidCallback? _action(KeyEvent event, EditableTextState? field) {
    final keyboard = HardwareKeyboard.instance;
    final control = keyboard.isControlPressed;
    final alt = keyboard.isAltPressed;
    final shift = keyboard.isShiftPressed;
    final key = event.logicalKey;
    final nav = app.nav;
    if (alt && !control) {
      return switch (key) {
        LogicalKeyboardKey.arrowLeft => nav.back,
        LogicalKeyboardKey.arrowRight => nav.forward,
        _ => null,
      };
    }
    if (control && !alt) {
      if (_letter(event) == LogicalKeyboardKey.keyC &&
          app.hasPick &&
          (field == null || field.textEditingValue.selection.isCollapsed)) {
        return app.copyPick;
      }
      final writing = field != null && field.textEditingValue.text.isNotEmpty;
      final number = switch (key) {
        LogicalKeyboardKey.digit1 || LogicalKeyboardKey.numpad1 => 1,
        LogicalKeyboardKey.digit2 || LogicalKeyboardKey.numpad2 => 2,
        LogicalKeyboardKey.digit3 || LogicalKeyboardKey.numpad3 => 3,
        _ => null,
      };
      if (number != null) {
        return () => app.presetKey(number);
      }
      final letter = _letter(event);
      if (letter == LogicalKeyboardKey.keyZ && writing && !shift) {
        _unwritten = field;
      }
      return switch (letter) {
        LogicalKeyboardKey.keyZ when !writing =>
          shift ? () => _redo(field) : _undo,
        LogicalKeyboardKey.keyY => () => _redo(field),
        LogicalKeyboardKey.comma => () {
          if (nav.top?.page.required ?? false) {
            nav.back();
          } else if (nav.covers.isNotEmpty || nav.place != Place.hub) {
            nav.go(Place.hub);
          }
        },
        LogicalKeyboardKey.tab => () => _tab(shift ? -1 : 1),
        _ => null,
      };
    }
    if (control || alt) {
      return null;
    }
    if (key == LogicalKeyboardKey.escape) {
      return () => nav.covers.isEmpty && nav.fold == null
          ? (nav.place == Place.hub ? null : nav.go(Place.hub))
          : nav.up();
    }
    if (nav.covers.isNotEmpty) {
      final leaf = switch (key) {
        LogicalKeyboardKey.pageDown => 1,
        LogicalKeyboardKey.pageUp => -1,
        _ => 0,
      };
      if (nav.top?.onTurn case final turn? when leaf != 0) {
        return () => turn(leaf);
      }
      final step = _way(key);
      final scope = FocusManager.instance.primaryFocus?.nearestScope;
      final writing = field != null && field.textEditingValue.text.isNotEmpty;
      return step == null || writing || scope == null
          ? null
          : () => aim(scope, step.dx, step.dy);
    }
    if (key == LogicalKeyboardKey.tab &&
        !shift &&
        (nav.place == Place.dash ||
            nav.place == Place.chat && (app.entryFocus?.hasFocus ?? false))) {
      return app.swapOwnLanguages;
    }
    if (field == null || field.widget.maxLines == 1) {
      final step = switch (key) {
        LogicalKeyboardKey.pageDown => 1,
        LogicalKeyboardKey.pageUp => -1,
        LogicalKeyboardKey.arrowDown when field == null => 1,
        LogicalKeyboardKey.arrowUp when field == null => -1,
        _ => 0,
      };
      if (step != 0 && nav.place.pages > 1) {
        return () => nav.turn(step);
      }
      if (step > 0 && nav.place == Place.about) {
        return app.showIntro;
      }
    }
    if (field == null &&
        nav.place == Place.chat &&
        (event.character?.trim().isNotEmpty ?? false)) {
      app.entryFocus?.requestFocus();
    }
    return null;
  }

  bool get _once => app.nav.top?.page.once ?? false;

  Future<void> _undo() async {
    if (!_once && await app.undo()) {
      _unwritten = null;
    }
  }

  Future<void> _redo(EditableTextState? field) async {
    final typing = field?.widget.undoController;
    final typed =
        field != null &&
        (field.textEditingValue.text.isNotEmpty ||
            field == _unwritten && typing!.value.canRedo);
    if (typed || _once || !await app.redo()) {
      typing?.redo();
    }
  }

  void _tab(int step) {
    if (app.nav.top?.page.required ?? false) {
      app.nav.back();
      return;
    }
    const tabs = [Place.dash, Place.chat, Place.hub, Place.about];
    app.nav.go(tabs[(app.nav.place.tab + step) % 4]);
  }
}
