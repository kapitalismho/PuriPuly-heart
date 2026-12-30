import 'dart:async';
import 'dart:ffi';
import 'dart:ui' as ui;

import 'package:flutter/gestures.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import 'model.dart';
import 'shell.dart';

@Native<Void Function(Pointer<Uint8>)>(isLeaf: true, symbol: 'UploadPanel')
external void _upload(Pointer<Uint8> pixels);

class PanelBinding extends WidgetsFlutterBinding {
  bool visible = true;

  void show(bool value) {
    visible = value;
    handleAppLifecycleStateChanged(
      value ? AppLifecycleState.resumed : AppLifecycleState.hidden,
    );
  }

  @override
  void handleAppLifecycleStateChanged(AppLifecycleState state) {
    super.handleAppLifecycleStateChanged(
      visible ? AppLifecycleState.resumed : AppLifecycleState.hidden,
    );
  }
}

class _Marker extends RepaintBoundary {
  const _Marker({required super.child});

  @override
  RenderRepaintBoundary createRenderObject(BuildContext context) =>
      _MarkedBox();
}

class _MarkedBox extends RenderRepaintBoundary {
  @override
  OffsetLayer updateCompositedLayer({required OffsetLayer? oldLayer}) =>
      oldLayer ?? _SequenceLayer();
}

class _SequenceLayer extends OffsetLayer {
  static int revision = 0;
  static final _black = _block(56, 0xff000000);
  static final _white = _block(4, 0xffffffff);

  static ui.Picture _block(double width, int color) {
    final recorder = ui.PictureRecorder();
    Canvas(recorder)
        .drawRect(Rect.fromLTWH(0, 0, width, 2), Paint()..color = Color(color));
    return recorder.endRecording();
  }

  @override
  void addChildrenToScene(ui.SceneBuilder builder) {
    super.addChildrenToScene(builder);
    revision = revision % 4095 + 1;
    builder.addPicture(const Offset(540, 850), _black);
    for (int i = 0; i <= 12; i++) {
      if (i == 12 || (revision & (1 << i)) != 0) {
        builder.addPicture(Offset(540 + 4.0 * i, 850), _white);
      }
    }
  }
}

class DashboardPanel extends StatefulWidget {
  const DashboardPanel({super.key, required this.model, required this.binding});
  final AppModel model;
  final PanelBinding binding;

  @override
  State<DashboardPanel> createState() => _DashboardPanelState();
}

class _DashboardPanelState extends State<DashboardPanel> {
  final _boundary = GlobalKey();
  final _mouse = _ControllerMouse();
  Timer? _expiry;
  bool _staging = false;
  bool _busy = false;
  bool _again = false;
  int _last = -1;
  int _generation = 0;

  @override
  void initState() {
    super.initState();
    widget.model.window.onPanel = _receive;
    widget.binding.addPersistentFrameCallback((_) {
      if (mounted) unawaited(_export());
    });
    widget.binding.addPostFrameCallback((_) => widget.model.window.ready());
  }

  @override
  void dispose() {
    widget.model.window.onPanel = null;
    _expiry?.cancel();
    super.dispose();
  }

  void _retire() {
    if (widget.binding.visible) return;
    if (_busy || !widget.model.canPark) {
      _expiry = Timer(const Duration(seconds: 15), _retire);
    } else {
      unawaited(widget.model.window.park());
    }
  }

  void _receive(MethodCall call) {
    switch (call.method) {
      case 'hide':
        _mouse.exit();
        _generation++;
        _again = false;
        widget.binding.show(false);
        _expiry?.cancel();
        _expiry = Timer(const Duration(minutes: 10), _retire);
      case 'show':
        _expiry?.cancel();
        _last = -1;
        widget.binding.show(true);
        widget.binding.scheduleFrame();
      case 'fallback':
        if (!_staging) {
          widget.model.core.journal.write(
            'SteamVR panel: using staging upload',
          );
        }
        _staging = true;
        _last = -1;
        widget.binding.scheduleFrame();
      case 'exit':
        _mouse.exit();
      case 'move' || 'down' || 'up' || 'scroll':
        final box = _boundary.currentContext?.findRenderObject() as RenderBox?;
        if (widget.binding.visible && box != null && box.hasSize) {
          _mouse.receive(box, call.method, call.arguments as List<double>);
        }
    }
  }

  Future<void> _export() async {
    final revision = _SequenceLayer.revision;
    if (!widget.binding.visible || revision == 0 || revision == _last) return;
    if (!_staging) {
      _last = revision;
      await widget.model.window.revision(revision);
      return;
    }
    if (_busy) {
      _again = true;
      return;
    }
    _last = revision;
    final epoch = _generation;
    _busy = true;
    try {
      final box =
          _boundary.currentContext!.findRenderObject() as RenderRepaintBoundary;
      final image = await box.toImage();
      try {
        final data = await image.toByteData(format: ui.ImageByteFormat.rawRgba);
        if (mounted &&
            widget.binding.visible &&
            epoch == _generation &&
            data != null &&
            data.lengthInBytes == 1136 * 850 * 4) {
          final pixels = data.buffer.asUint8List(
            data.offsetInBytes,
            data.lengthInBytes,
          );
          _upload(pixels.address);
        }
      } finally {
        image.dispose();
      }
    } finally {
      _busy = false;
      if (_again && mounted && widget.binding.visible) {
        _again = false;
        widget.binding.scheduleFrame();
      }
    }
  }

  @override
  Widget build(BuildContext context) => Directionality(
    textDirection: TextDirection.ltr,
    child: FittedBox(
      fit: BoxFit.fill,
      child: SizedBox(
        width: 1136,
        height: 852,
        child: Align(
          alignment: Alignment.topLeft,
          child: RepaintBoundary(
            key: _boundary,
            child: _Marker(
              child: SizedBox(
                width: 1136,
                height: 850,
                child: AppWindow(model: widget.model),
              ),
            ),
          ),
        ),
      ),
    ),
  );
}

final class _ControllerMouse {
  static const _kind = PointerDeviceKind.mouse;
  static const _device = 2;
  final _time = Stopwatch()..start();
  Offset? _position;
  bool _down = false;
  int _pointer = 0;

  void _send(PointerEvent event) =>
      WidgetsBinding.instance.handlePointerEvent(event);

  void exit() {
    final previous = _position;
    if (previous == null) return;
    if (_down) {
      _send(
        PointerCancelEvent(
          pointer: _pointer,
          device: _device,
          kind: _kind,
          position: previous,
          timeStamp: _time.elapsed,
        ),
      );
    }
    _send(
      PointerRemovedEvent(
        device: _device,
        kind: _kind,
        position: previous,
        timeStamp: _time.elapsed,
      ),
    );
    _down = false;
    _position = null;
  }

  void receive(RenderBox box, String action, List<double> input) {
    final time = _time.elapsed;
    final previous = _position;
    if (action == 'scroll') {
      if (previous != null) {
        _send(
          PointerScrollEvent(
            device: _device,
            kind: _kind,
            position: previous,
            timeStamp: time,
            scrollDelta: Offset(input[0], -input[1]) * 85,
          ),
        );
      }
      return;
    }
    final position = box.localToGlobal(
      Offset(input[0].clamp(0, 1135.99), input[1].clamp(0, 849.99)),
    );
    if (previous == null) {
      _send(
        PointerAddedEvent(
          device: _device,
          kind: _kind,
          position: position,
          timeStamp: time,
        ),
      );
    }
    if (position != previous) {
      _position = position;
      final delta = previous == null ? Offset.zero : position - previous;
      if (_down) {
        _send(
          PointerMoveEvent(
            pointer: _pointer,
            device: _device,
            kind: _kind,
            position: position,
            delta: delta,
            buttons: kPrimaryMouseButton,
            timeStamp: time,
          ),
        );
      } else {
        _send(
          PointerHoverEvent(
            device: _device,
            kind: _kind,
            position: position,
            delta: delta,
            timeStamp: time,
          ),
        );
      }
    }
    if (action == 'down' && !_down) {
      _down = true;
      _send(
        PointerDownEvent(
          pointer: ++_pointer,
          device: _device,
          kind: _kind,
          position: position,
          buttons: kPrimaryMouseButton,
          timeStamp: time,
        ),
      );
    } else if (action == 'up' && _down) {
      _down = false;
      _send(
        PointerUpEvent(
          pointer: _pointer,
          device: _device,
          kind: _kind,
          position: position,
          timeStamp: time,
        ),
      );
    }
  }
}
