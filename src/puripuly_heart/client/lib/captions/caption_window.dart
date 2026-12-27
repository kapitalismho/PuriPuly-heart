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

Future<void> runCaptions() async {
  WidgetsFlutterBinding.ensureInitialized();
  final captions = _Captions();
  PlatformDispatcher.instance.onError = (error, trace) {
    unawaited(captions.fail('runtime_crashed', error, trace));
    return true;
  };
  await captions.start();
}

final class _Captions extends ChangeNotifier {
  final _parent = CaptionParent();
  late final Catalog _texts;
  final _window = NativeWindow();
  final _planner = CaptionPlanner();
  final _early = <CaptionOrder>[];
  CaptionScene _scene = const CaptionScene();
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
      final opening = await _parent.open(_receive);
      if (opening == null) {
        await _leave(0);
        return;
      }
      _phase = 'connected';
      _texts = Catalog(opening.locale);
      _scene = opening.scene;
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
    if (order is Stop) {
      unawaited(_leave(0));
    } else if (_ready) {
      _apply(order);
    } else {
      _early.add(order);
    }
  }

  void _apply(CaptionOrder order) {
    switch (order) {
      case ShowScene(:final scene):
        final moving = scene.calibration == _scene.calibration;
        _scene = scene;
        _render(moving: moving);
        _parent.applied(scene);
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
      case Stop():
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

  Future<void> fail(String reason, [Object? error, StackTrace? trace]) async {
    if (_leaving) {
      return;
    }
    if (error != null) {
      stderr.writeln('${error.runtimeType}\n${trace ?? ''}');
    }
    _parent.failed(reason, phase: _phase);
    await _leave(1);
  }

  Future<void> _leave(int code) async {
    if (_leaving) {
      return;
    }
    _leaving = true;
    try {
      await _window.retire();
      await _parent.close();
    } finally {
      exit(code);
    }
  }
}
