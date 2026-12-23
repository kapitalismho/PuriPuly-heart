import 'dart:async';
import 'dart:io';
import 'dart:ui' show PlatformDispatcher;

import 'package:flutter/scheduler.dart';
import 'package:flutter/widgets.dart';

import '../app/native.dart';
import '../core/catalog.dart';
import '../ui/fonts.dart';
import 'bridge.dart';
import 'caption_view.dart';
import 'plan.dart';
import 'scene.dart';

Future<void> runCaptions(List<String> arguments) async {
  WidgetsFlutterBinding.ensureInitialized();
  final CaptionManifest manifest;
  try {
    manifest = CaptionManifest.read(arguments);
  } on CaptionFailure catch (failure) {
    final bridge = CaptionBridge(null)
      ..tell('startup_error', {'failure_reason': failure.reason});
    await bridge.close();
    exit(1);
  }
  final captions = _Captions(CaptionBridge(manifest), Catalog(manifest.locale));
  PlatformDispatcher.instance.onError = (error, trace) {
    unawaited(captions.fail('runtime_crashed', error, trace));
    return true;
  };
  await captions.start();
}

final class _Captions extends ChangeNotifier {
  _Captions(this._bridge, this._texts);

  final CaptionBridge _bridge;
  final Catalog _texts;
  final _window = NativeWindow();
  final _planner = CaptionPlanner();
  final _waiting = <CaptionScene>[];
  final _early = <Map<String, Object?>>[];
  CaptionScene _scene = const CaptionScene();
  int _revision = -1;
  Rect? _place;
  double _opacity = .6;
  bool _swapped = false;
  bool _editing = true;
  bool _ready = false;
  bool _leaving = false;
  String _phase = 'launched';
  CaptionPlan? _plan;

  Future<void> start() async {
    runApp(
      WidgetsApp(
        color: const Color(0xFF000000),
        debugShowCheckedModeBanner: false,
        builder: (context, _) => MediaQuery.withNoTextScaling(
          child: FocusScope(
            autofocus: true,
            child: ListenableBuilder(listenable: this, builder: _build),
          ),
        ),
      ),
    );
    try {
      final fonts = loadFont(captionCjk);
      final opening = await _bridge.open(_receive, _lost);
      _phase = 'connected';
      final controls = opening['startup_runtime_controls'];
      if (controls is! List ||
          !controls.every((item) => item is Map && item['command'] is String)) {
        throw const CaptionFailure('runtime_control_invalid');
      }
      _scene = CaptionScene.fromMessage(opening);
      _revision = _scene.revision;
      for (final item in controls) {
        _apply((item as Map).cast<String, Object?>());
      }
      final place = _place;
      if (place == null) {
        throw const CaptionFailure('window_bounds_failed');
      }
      _window
        ..onClose = (() => unawaited(_leave(0)))
        ..onMoved = (() => unawaited(_moved()));
      await fonts;
      await _window.title(_texts('desktop_overlay.window.title'));
      await _window.setBounds(place);
      _phase = 'bounds_confirmed';
      _render(moving: false);
      SchedulerBinding.instance.scheduleForcedFrame();
      await SchedulerBinding.instance.endOfFrame;
      await _window.show();
      if (!_editing) {
        await _pass();
      }
      if ((await _window.bounds())['visible'] != true) {
        throw const CaptionFailure('window_reveal_lost');
      }
      _phase = 'visible_confirmed';
    } on CaptionFailure catch (failure, trace) {
      return fail(failure.reason, failure, trace);
    } on Exception catch (error, trace) {
      return fail('window_configuration_failed', error, trace);
    }
    _bridge.visible();
    if (!_editing) {
      _tellMode();
    }
    _ready = true;
    _phase = 'ready';
    _bridge.ready();
    _early
      ..forEach(_apply)
      ..clear();
  }

  Widget _build(BuildContext context, Widget? child) => switch (_plan) {
    final plan? => Align(
      alignment: Alignment.topLeft,
      child: SizedBox.fromSize(
        size: plan.size,
        child: CaptionView(
          plan: plan,
          epoch: _planner.epoch,
          turns: _planner.turns,
          lockWords: _texts('settings.overlay.desktop.empty_state.action.lock'),
          onLock: () => _edit(false),
          onDrag: _window.drag,
        ),
      ),
    ),
    null => const SizedBox.shrink(),
  };

  CaptionPlan _planFor(CaptionScene scene) => _planner.plan(
    scene,
    size: _place!.size,
    editing: _editing,
    opacity: _opacity,
    swapped: _swapped,
  );

  void _render({required bool moving}) {
    final plan = _plan = _planFor(_scene);
    _planner.settle(plan, moving: moving);
    notifyListeners();
  }

  void _receive(Map<String, Object?> message) {
    if (_leaving) {
      return;
    }
    switch (message['type']) {
      case 'shutdown':
        unawaited(_leave(0));
      case 'snapshot':
        final scene = CaptionScene.fromMessage(message);
        if (scene.revision <= _revision) {
          return;
        }
        _revision = scene.revision;
        if (_waiting.isEmpty) {
          Timer.run(_flush);
        }
        _waiting.add(scene);
      case 'runtime_control':
        final control = message['payload'];
        if (control is! Map || control['command'] is! String) {
          unawaited(fail('runtime_control_invalid'));
          return;
        }
        if (!_ready) {
          _early.add(control.cast());
          return;
        }
        _flush();
        _apply(control.cast());
    }
  }

  void _flush() {
    if (!_ready || _waiting.isEmpty || _leaving) {
      if (_waiting.isNotEmpty && !_leaving) {
        Timer(const Duration(milliseconds: 8), _flush);
      }
      return;
    }
    final scenes = [..._waiting];
    _waiting.clear();
    final next = scenes.removeLast();
    for (final scene in scenes) {
      _planner.pass(_planFor(scene));
    }
    final moving = next.calibration == _scene.calibration;
    _scene = next;
    _render(moving: moving);
  }

  void _apply(Map<String, Object?> control) {
    switch (control) {
      case {'command': 'set_interaction_mode', 'mode': 'edit'}:
        _edit(true);
      case {'command': 'set_interaction_mode', 'mode': 'pass_through'}:
        _edit(false);
      case {
        'command': 'apply_window_bounds',
        'x': final num x,
        'y': final num y,
        'width': final num width && >= 480,
        'height': final num height && >= 160,
      }:
        final place = Rect.fromLTWH(
          x.toDouble(),
          y.toDouble(),
          width.toDouble(),
          height.toDouble(),
        );
        if (_place?.size != place.size) {
          _planner.forgetWidths();
        }
        _place = place;
        if (_ready) {
          unawaited(_window.setBounds(place));
          _render(moving: false);
        }
      case {
        'command': 'apply_visual_config',
        'background_alpha': final num opacity && >= 0 && <= 1,
      }:
        _opacity = opacity.toDouble();
        _swapped = control['swap_caption_languages'] == true;
        if (_ready) {
          _render(moving: false);
        }
    }
  }

  Future<void> _pass() async {
    if (!await _window.clickThrough(enabled: !_editing)) {
      stderr.writeln('caption window was not raised');
    }
  }

  void _edit(bool editing) {
    if (_editing == editing || _leaving) {
      return;
    }
    _editing = editing;
    if (_ready) {
      unawaited(_pass());
      _render(moving: false);
      _tellMode();
    }
  }

  void _tellMode() => _bridge.happened({
    'event': 'interaction_mode_changed',
    'mode': _editing ? 'edit' : 'pass_through',
  });

  Future<void> _moved() async {
    if (!_ready || !_editing || _leaving) {
      return;
    }
    final bounds = await _window.bounds();
    final at = Offset(bounds['x']! as double, bounds['y']! as double);
    if (!_editing || _leaving || (at - _place!.topLeft).distance < .9) {
      return;
    }
    final size = _place!.size;
    _place = at & size;
    _bridge.happened({
      'event': 'window_bounds_changed',
      'source': 'user',
      'persist': true,
      'generation': CaptionBridge.generation,
      'x': at.dx,
      'y': at.dy,
      'width': size.width,
      'height': size.height,
    });
  }

  void _lost() => unawaited(fail('runtime_disconnected'));

  Future<void> fail(String reason, [Object? error, StackTrace? trace]) async {
    if (_leaving) {
      return;
    }
    if (error != null) {
      stderr.writeln('$error\n${trace ?? ''}');
    }
    final place = _place;
    _bridge.tell(_ready ? 'runtime_error' : 'startup_error', {
      'failure_reason': reason,
      'startup_phase': _phase,
      if (place != null)
        'evidence': {
          'startup_phase': _phase,
          'target': 'desktop',
          'desktop_target': true,
          'generation': CaptionBridge.generation,
          'canonical_bounds': [
            place.left,
            place.top,
            place.width,
            place.height,
          ],
        },
    });
    await _leave(1);
  }

  Future<void> _leave(int code) async {
    if (_leaving) {
      return;
    }
    _leaving = true;
    try {
      _bridge.tell('shutdown_ack');
      await _window.retire();
      _bridge.tell('shutdown_complete');
      await _bridge.close();
    } finally {
      exit(code);
    }
  }
}
