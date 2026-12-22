import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../app/stage.dart';
import '../core/protocol.dart';
import '../covers/options_cover.dart';
import '../ui/fit_text.dart';
import '../ui/kit.dart';
import '../ui/tokens.dart';
import 'setting_card.dart';

const _input = 'audio.input_device';
const _host = 'audio.input_host_api';
const _loopback = 'audio.loopback_target';

class AudioScreen extends StatefulWidget {
  const AudioScreen({super.key});

  @override
  State<AudioScreen> createState() => _AudioScreenState();
}

class _AudioScreenState extends State<AudioScreen> {
  static const _title = 'settings.section.loopback_audio';
  static const _always = {Feed.conversation, Feed.chat};

  final _last = <bool, String>{};
  late final AppModel _app = context.app;

  @override
  void initState() {
    super.initState();
    _app.core.levels.value = null;
    _app.core.link.watch({..._always, Feed.levelsSelf, Feed.levelsPeer});
    unawaited(_app.core.run(const AudioRefreshDevicesCommand()));
  }

  @override
  void dispose() {
    _app.core.link.watch(_always);
    super.dispose();
  }

  String _name(String field) {
    final chosen = _app.core.chosen(field);
    if (chosen != null) {
      return _app.text.option(chosen);
    }
    final value = _app.core.settings.text(field);
    return value.replaceFirst(RegExp('^(process|device):'), '');
  }

  void _turnLoopback(bool process) {
    final now = _app.core.settings.text(_loopback);
    _last[process] = now;
    final wanted = process ? 'device:' : 'process:';
    final options =
        _app.core.rule(_loopback)?.options ?? const <Option>[];
    final next =
        _last[!process] ??
        options
            .where(
              (item) =>
                  item.value == 'device:' ||
                  '${item.value}'.startsWith('${wanted}vrchat'),
            )
            .where((item) => '${item.value}'.startsWith(wanted))
            .firstOrNull
            ?.value;
    if (next == null) {
      _app.nav.open(OptionsCover(_loopback, _title));
    } else {
      _app.change({_loopback: next});
    }
  }

  @override
  Widget build(BuildContext context) {
    final app = _app;
    return ListenableBuilder(
      listenable: Listenable.merge([app.live, app.nav]),
      builder: (context, _) {
        final text = app.text;
        final surface = Tones.of(context).surface;
        final picking = app.nav.fold == 'host';
        final process = app.core.settings
            .text(_loopback)
            .startsWith('process:');
        PanelSpec card(int index, String title, bool open, Widget meter,
                List<Widget> keys) =>
            PanelSpec(
              id: title,
              box: Rect.fromLTWH(index * 560, 0, 544, 689),
              color: surface,
              child: Stack(
                clipBehavior: Clip.none,
                children: [
                  CardTitle(text(title)),
                  Positioned(
                    left: 0,
                    right: 0,
                    top: 0,
                    bottom: 0,
                    child: IgnorePointer(
                      ignoring: open,
                      child: AnimatedOpacity(
                        duration: const Duration(milliseconds: 200),
                        opacity: open ? 0 : 1,
                        child: meter,
                      ),
                    ),
                  ),
                  Positioned(
                    left: 20,
                    right: 20,
                    bottom: 32,
                    child: FoldKeys(open: open, keys: keys),
                  ),
                ],
              ),
            );
        return Board(
          panels: [
            card(
              0,
              'settings.section.microphone_audio',
              picking,
              const Meter(peer: false),
              picking
                  ? optionKeys(context, _host)
                  : [
                      KeyCap(
                        _name(_input),
                        size: KeySize.value,
                        onTap: () => app.nav.open(
                          OptionsCover(
                            _input,
                            'settings.section.microphone_audio',
                          ),
                        ),
                      ),
                      KeyCap(
                        _name(_host),
                        size: KeySize.sub,
                        onTap: () => app.nav.setFold('host'),
                      ),
                    ],
            ),
            card(
              1,
              _title,
              false,
              const Meter(peer: true),
              [
                KeyCap(
                  _name(_loopback),
                  size: KeySize.value,
                  onTap: () => app.nav.open(
                    OptionsCover(_loopback, _title),
                  ),
                ),
                KeyCap(
                  text(
                    process
                        ? 'settings.desktop_audio.section.process'
                        : 'settings.desktop_audio.section.device',
                  ),
                  size: KeySize.sub,
                  onTap: () => _turnLoopback(process),
                ),
              ],
            ),
          ],
        );
      },
    );
  }
}

class Meter extends StatefulWidget {
  const Meter({super.key, required this.peer});

  final bool peer;

  @override
  State<Meter> createState() => _MeterState();
}

class _MeterState extends State<Meter> {
  static const _bars = 12;
  static const _span = Duration(milliseconds: 90);
  static const _height = 330.0;

  final _heard = MeterHistory(_bars, _span);
  bool _hover = false;
  double? _held;
  Message? _failure;

  late final AppModel _app = context.app;

  String get _field => widget.peer
      ? 'peer_vad.speech_threshold'
      : 'self_vad.speech_threshold';

  @override
  void initState() {
    super.initState();
    _app.core.levels.addListener(_hear);
  }

  @override
  void dispose() {
    _app.core.levels.removeListener(_hear);
    _heard.dispose();
    super.dispose();
  }

  void _hear() {
    final channels = _app.core.levels.value?.channels;
    final level = widget.peer ? channels?.peer : channels?.self;
    if (level == null) {
      return;
    }
    if (level.failure?.id != _failure?.id) {
      setState(() => _failure = level.failure);
    }
    _heard.add(level.probability);
  }

  void _drag(double y) {
    final rule = _app.core.rule(_field);
    final step = rule?.step?.toDouble() ?? .05;
    final low = rule?.minimum?.toDouble() ?? .1;
    final high = rule?.maximum?.toDouble() ?? 1;
    final raw = 1 - (y - 112) / _height;
    final value = ((raw / step).round() * step).clamp(low, high);
    final next = (value * 100).round() / 100;
    if (next != _held) {
      setState(() => _held = next);
    }
  }

  void _drop() {
    final held = _held;
    if (held == null) {
      return;
    }
    if (held != _app.core.settings.number(_field)) {
      _app.change({_field: held});
    }
    setState(() => _held = null);
  }

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    final threshold = _held ?? _app.core.settings.number(_field);
    final dragging = _held != null;
    final line = 112 + _height * (1 - threshold);
    return Stack(
      clipBehavior: Clip.none,
      children: [
        Positioned(
          left: 32,
          right: 18,
          top: 82,
          height: _height + 60,
          child: MouseRegion(
            cursor: SystemMouseCursors.resizeUpDown,
            onEnter: (_) => setState(() => _hover = true),
            onExit: (_) => setState(() => _hover = false),
            child: GestureDetector(
              behavior: HitTestBehavior.opaque,
              onVerticalDragDown: (details) =>
                  _drag(details.localPosition.dy + 82),
              onVerticalDragUpdate: (details) =>
                  _drag(details.localPosition.dy + 82),
              onVerticalDragEnd: (_) => _drop(),
              onVerticalDragCancel: _drop,
            ),
          ),
        ),
        Positioned(
          left: 32,
          right: 32,
          top: 112,
          height: _height,
          child: IgnorePointer(
            child: RepaintBoundary(
              child: CustomPaint(
                painter: _MeterPainter(
                  _heard,
                  threshold,
                  tones.skin,
                  tones.primary,
                ),
              ),
            ),
          ),
        ),
        if (_failure case final failure?)
          Positioned(
            left: 32,
            right: 160,
            top: 104,
            child: FitText(
              _app.text.message(failure),
              size: 28,
              lines: 3,
              height: 1.3,
              color: tones.primary,
            ),
          ),
        Positioned(
          left: 0,
          right: 32,
          top: line - 4,
          height: 8,
          child: IgnorePointer(
            child: DecoratedBox(
              decoration: BoxDecoration(
                color: tones.on,
                borderRadius: const BorderRadius.horizontal(
                  right: Radius.circular(4),
                ),
              ),
            ),
          ),
        ),
        Positioned(
          right: 18,
          top: line - 26,
          width: 104,
          height: 56,
          child: IgnorePointer(
            child: AnimatedSlide(
              duration: Time.hover,
              curve: Curve$.back,
              offset: Offset(dragging ? -21 / 104 : 0, 0),
              child: AnimatedScale(
                duration: Time.hover,
                curve: Curve$.back,
                scale: dragging
                    ? 1.5
                    : _hover
                    ? 1.06
                    : 1,
                child: DecoratedBox(
                  decoration: BoxDecoration(
                    color: tones.on,
                    borderRadius: BorderRadius.circular(16),
                    boxShadow: [
                      BoxShadow(
                        color: Color.lerp(
                          const Color(0xff000000),
                          tones.on,
                          .7,
                        )!,
                        offset: const Offset(0, 7),
                      ),
                    ],
                  ),
                  child: Center(
                    child: FitText(
                      threshold.toStringAsFixed(2),
                      size: 28,
                      height: 1,
                      color: tones.bg,
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      ],
    );
  }
}

class MeterHistory extends ChangeNotifier {
  MeterHistory(int count, this.span)
    : values = List.filled(count, 0, growable: false);

  final List<double> values;
  final Duration span;
  final _clock = Stopwatch()..start();
  double _peak = 0;

  void add(double value) {
    if (value > _peak) {
      _peak = value;
    }
    if (_clock.elapsed >= span) {
      _clock.reset();
      for (var index = 1; index < values.length; index++) {
        values[index - 1] = values[index];
      }
      values.last = _peak;
      _peak = 0;
      notifyListeners();
    }
  }
}

class _MeterPainter extends CustomPainter {
  _MeterPainter(this.heard, this.threshold, this.quiet, this.loud)
    : super(repaint: heard);

  final MeterHistory heard;
  final double threshold;
  final Color quiet;
  final Color loud;

  @override
  void paint(Canvas canvas, Size size) {
    const width = 26.0;
    final values = heard.values;
    final step = (size.width - width) / (values.length - 1);
    final paint = Paint();
    for (final (index, value) in values.indexed) {
      final height = (value * size.height).clamp(width, size.height);
      paint.color = value >= threshold ? loud : quiet;
      canvas.drawRRect(
        RRect.fromLTRBR(
          index * step,
          size.height - height,
          index * step + width,
          size.height,
          const Radius.circular(13),
        ),
        paint,
      );
    }
  }

  @override
  bool shouldRepaint(_MeterPainter old) =>
      old.threshold != threshold ||
      old.quiet != quiet ||
      old.loud != loud ||
      old.heard != heard;
}
