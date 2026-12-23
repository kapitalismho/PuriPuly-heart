import 'dart:async';
import 'dart:io';
import 'dart:ui' show PlatformDispatcher;

import 'package:flutter/scheduler.dart';
import 'package:flutter/widgets.dart';

import '../app/native.dart';
import '../core/catalog.dart';
import '../ui/fonts.dart';
import 'caption_view.dart';
import 'parent.dart';
import 'plan.dart';
import 'scene.dart';

Future<void> runCaptions(List<String> arguments) async {
  WidgetsFlutterBinding.ensureInitialized();
  final captions = _Captions(CaptionParent(arguments));
  PlatformDispatcher.instance.onError = (error, trace) {
    unawaited(captions.fail('runtime_crashed', error, trace));
    return true;
  };
  await captions.start();
}

final class _Captions extends ChangeNotifier {
  _Captions(this._parent);

  final CaptionParent _parent;
  late final Catalog _texts;
  final _window = NativeWindow();
  final _planner = CaptionPlanner();
  final _waiting = <CaptionScene>[];
  final _early = <CaptionOrder>[];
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
      final opening = await _parent.open(_receive, _lost);
      if (opening == null) {
        await _leave(0);
        return;
      }
      _phase = 'connected';
      _texts = Catalog(opening.locale);
      _scene = opening.scene;
      _revision = _scene.revision;
      _place = opening.place;
      _opacity = opening.opacity;
      _swapped = opening.swapped;
      _editing = opening.editing;
      _window
        ..onClose = (() => unawaited(_leave(0)))
        ..onMoved = (() => unawaited(_moved()));
      await fonts;
      await _window.title(_texts('desktop_overlay.window.title'));
      await _window.setBounds(opening.place);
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
    _parent.visible();
    if (!_editing) {
      _tellMode();
    }
    _ready = true;
    _phase = 'ready';
    _parent
      ..ready()
      ..applied(_scene);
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

  void _receive(CaptionOrder order) {
    if (_leaving) {
      return;
    }
    switch (order) {
      case Stop():
        unawaited(_leave(0));
      case ShowScene(:final scene):
        if (scene.revision <= _revision) {
          return;
        }
        _revision = scene.revision;
        if (_waiting.isEmpty) {
          Timer.run(_flush);
        }
        _waiting.add(scene);
      case Place() || Dress() || Unlock():
        if (!_ready) {
          _early.add(order);
          return;
        }
        _flush();
        _apply(order);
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
    _parent.applied(next);
  }

  void _apply(CaptionOrder order) {
    switch (order) {
      case Unlock(:final editing):
        _edit(editing);
      case Place(:final bounds):
        if (_place?.size != bounds.size) {
          _planner.forgetWidths();
        }
        _place = bounds;
        unawaited(_window.setBounds(bounds));
        _render(moving: false);
      case Dress(:final opacity, :final swapped):
        _opacity = opacity;
        _swapped = swapped;
        _render(moving: false);
      case ShowScene() || Stop():
        break;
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

  void _tellMode() => _parent.unlocked(editing: _editing);

  Future<void> _moved() async {
    if (!_ready || !_editing || _leaving) {
      return;
    }
    final bounds = await _window.bounds();
    final at = Offset(bounds['x']! as double, bounds['y']! as double);
    if (!_editing || _leaving || (at - _place!.topLeft).distance < .9) {
      return;
    }
    _parent.moved(_place = at & _place!.size);
  }

  void _lost(String reason) => unawaited(fail(reason));

  Future<void> fail(String reason, [Object? error, StackTrace? trace]) async {
    if (_leaving) {
      return;
    }
    if (error != null) {
      stderr.writeln('$error\n${trace ?? ''}');
    }
    _parent.failed(reason, phase: _phase, ready: _ready, place: _place);
    await _leave(1);
  }

  Future<void> _leave(int code) async {
    if (_leaving) {
      return;
    }
    _leaving = true;
    try {
      _parent.leaving();
      await _window.retire();
      _parent.left();
      await _parent.close();
    } finally {
      exit(code);
    }
  }
}
