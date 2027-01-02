import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../ui/fit_text.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/photo_art.dart';
import '../ui/press.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';

const _sceneCount = photoGuideSceneCount;
const _sceneMs = 3600;
const _totalMs = _sceneCount * _sceneMs;

final class PhotoGuideCover extends CoverPage {
  const PhotoGuideCover({this.onDismiss, this.initialStep = 0});

  final VoidCallback? onDismiss;
  final int initialStep;

  @override
  String get name => 'photo-guide';

  @override
  bool get once => true;

  @override
  bool get bare => true;

  @override
  Widget build(BuildContext context) => _PhotoGuide(page: this);
}

class _PhotoGuide extends StatefulWidget {
  const _PhotoGuide({required this.page});

  final PhotoGuideCover page;

  @override
  State<_PhotoGuide> createState() => _PhotoGuideState();
}

class _PhotoGuideState extends State<_PhotoGuide>
    with SingleTickerProviderStateMixin {
  late final AppModel _app = context.app;
  late final AnimationController _clock = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: _totalMs),
    value: (widget.page.initialStep.clamp(0, _sceneCount - 1)) / _sceneCount,
  );
  OpenCover? _cover;
  bool _paused = false;
  bool _dismissed = false;

  int get _step {
    final index = (_clock.value * _sceneCount).floor();
    return index.clamp(0, _sceneCount - 1);
  }

  bool get _completed => _clock.value >= 1 - 1e-6;

  @override
  void initState() {
    super.initState();
    _app.nav.addListener(_navChanged);
    _clock
      ..addListener(_tick)
      ..addStatusListener(_status);
    if (!_completed) {
      _clock.forward();
    }
  }

  void _navChanged() {
    final cover = _cover;
    if (cover != null && !_app.nav.covers.contains(cover)) {
      _clock.stop();
      _markSeen();
    }
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    final cover = CoverScope.of(context);
    if (!identical(_cover, cover)) {
      if (_cover?.onTurn == _turn) {
        _cover?.onTurn = null;
      }
      _cover = cover..onTurn = _turn;
    }
  }

  @override
  void dispose() {
    _app.nav.removeListener(_navChanged);
    if (_cover?.onTurn == _turn) {
      _cover?.onTurn = null;
    }
    _clock
      ..removeListener(_tick)
      ..removeStatusListener(_status)
      ..dispose();
    _markSeen();
    super.dispose();
  }

  late int _shownStep = _step;

  void _tick() {
    final step = _step;
    if (step != _shownStep) {
      _shownStep = step;
      setState(() {});
    }
  }

  void _status(AnimationStatus status) {
    if (status == AnimationStatus.completed) {
      setState(() => _paused = true);
    }
  }

  bool _turn(int delta) {
    final target = (_step + delta).clamp(0, _sceneCount - 1);
    if (target == _step) {
      return false;
    }
    _jumpTo(target, play: !_paused);
    return true;
  }

  void _jumpTo(int step, {required bool play}) {
    final clamped = step.clamp(0, _sceneCount - 1);
    _clock.value = (clamped + (play ? 0.0 : 0.78)) / _sceneCount;
    setState(() {
      _shownStep = clamped;
      _paused = !play;
    });
    if (play) {
      _clock.forward();
    } else {
      _clock.stop();
    }
  }

  void _togglePlay() {
    if (_completed) {
      _replay();
      return;
    }
    if (_paused) {
      setState(() => _paused = false);
      _clock.forward();
    } else {
      _clock.stop();
      setState(() => _paused = true);
    }
  }

  void _replay() => _jumpTo(0, play: true);

  void _markSeen() {
    if (!_dismissed) {
      _dismissed = true;
      widget.page.onDismiss?.call();
    }
  }

  void _close() {
    _clock.stop();
    _markSeen();
    _app.nav.close(page: widget.page);
  }

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    final text = app.text;
    final tones = Tones.of(context);
    final step = _step;
    final finished = _completed;
    final stepNum = step + 1;

    return ColoredBox(
      color: tones.bg,
      child: Stack(
        fit: StackFit.expand,
        children: [
          const Positioned(
            left: 0,
            right: 0,
            top: 0,
            height: 68,
            child: DragArea(),
          ),
          Positioned(
            left: 24,
            right: 236,
            top: 14,
            height: 56,
            child: Row(
              children: [
                Glyph(Icons$.photo, size: 32, color: tones.primary),
                const SizedBox(width: 12),
                Expanded(
                  child: FitText(
                    text('settings.photo.guide.title'),
                    size: 32,
                    color: tones.on,
                  ),
                ),
                const SizedBox(width: 16),
                Row(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    for (var i = 0; i < _sceneCount; i++) ...[
                      if (i > 0) const SizedBox(width: 6),
                      AnimatedContainer(
                        duration: Time.hover,
                        curve: Curve$.cubic,
                        width: i == step ? 24 : 9,
                        height: 9,
                        decoration: BoxDecoration(
                          color: i <= step ? tones.primary : tones.edge,
                          borderRadius: BorderRadius.circular(5),
                        ),
                      ),
                    ],
                  ],
                ),
                const SizedBox(width: 12),
                FitText(
                  '$stepNum / $_sceneCount',
                  size: 20,
                  color: tones.label,
                ),
                if (!finished) ...[
                  const SizedBox(width: 18),
                  FlatWord(
                    text('settings.photo.guide.skip'),
                    size: 22,
                    ink: tones.label,
                    onTap: _close,
                  ),
                ],
              ],
            ),
          ),
          Positioned(
            left: 16,
            top: 84,
            width: 664,
            height: 656,
            child: ClipRRect(
              borderRadius: BorderRadius.circular(panelRadius),
              child: ColoredBox(
                color: tones.surface,
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    SizedBox(
                      height: 446,
                      child: GestureDetector(
                        behavior: HitTestBehavior.opaque,
                        onTap: _togglePlay,
                        child: ListenableBuilder(
                          listenable: app.core.settings,
                          builder: (context, _) {
                            final selfCode = app.core.settings.text(
                              'languages.source',
                            );
                            final selfLanguage = selfCode.isEmpty
                                ? '–'
                                : text.language(selfCode);
                            return RepaintBoundary(
                              child: CustomPaint(
                                size: const Size(664, 446),
                                painter: PhotoGuideStagePainter(
                                  clock: _clock,
                                  tones: tones,
                                  text: text,
                                  selfCode: selfCode,
                                  selfLanguage: selfLanguage,
                                ),
                              ),
                            );
                          },
                        ),
                      ),
                    ),
                    Padding(
                      padding: const EdgeInsets.fromLTRB(24, 6, 24, 10),
                      child: _ProgressBar(
                        clock: _clock,
                        tones: tones,
                        onSelect: (index) => _jumpTo(index, play: !_paused),
                      ),
                    ),
                    Expanded(
                      child: Padding(
                        padding: const EdgeInsets.fromLTRB(28, 6, 28, 20),
                        child: _StepCaption(
                          child: Column(
                            key: ValueKey('${text.locale}:$step'),
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Row(
                                children: [
                                  Container(
                                    padding: const EdgeInsets.symmetric(
                                      horizontal: 11,
                                      vertical: 4,
                                    ),
                                    decoration: BoxDecoration(
                                      color: tones.primary,
                                      borderRadius: BorderRadius.circular(8),
                                    ),
                                    child: FitText(
                                      '0$stepNum',
                                      size: 18,
                                      color: tones.onPrimary,
                                    ),
                                  ),
                                  const SizedBox(width: 12),
                                  Expanded(
                                    child: FitText(
                                      text(
                                        'settings.photo.guide.step$stepNum.title',
                                      ),
                                      size: 30,
                                      color: tones.on,
                                    ),
                                  ),
                                ],
                              ),
                              const SizedBox(height: 12),
                              Expanded(
                                child: FitText(
                                  text(
                                    'settings.photo.guide.step$stepNum.body',
                                  ),
                                  size: 21,
                                  lines: 4,
                                  height: 1.38,
                                  color: tones.on.withValues(alpha: .88),
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
          Positioned(
            left: 696,
            top: 84,
            width: 424,
            height: 656,
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                for (var i = 0; i < _sceneCount; i++) ...[
                  if (i > 0) const SizedBox(height: 12),
                  _StepTile(
                    index: i,
                    active: i == step,
                    title: text('settings.photo.guide.step${i + 1}.title'),
                    brief: text('settings.photo.guide.step${i + 1}.brief'),
                    onTap: () => _jumpTo(i, play: true),
                  ),
                ],
                const SizedBox(height: 14),
                Expanded(
                  child: Container(
                    padding: const EdgeInsets.fromLTRB(18, 14, 18, 14),
                    decoration: BoxDecoration(
                      color: tones.tonal,
                      borderRadius: BorderRadius.circular(panelRadius),
                    ),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        FitText(
                          text('settings.photo.guide.help.title'),
                          size: 19,
                          color: tones.primary,
                        ),
                        const SizedBox(height: 6),
                        Expanded(
                          child: FitText(
                            text('settings.photo.guide.help.body'),
                            size: 16,
                            lines: 4,
                            height: 1.32,
                            color: tones.on,
                          ),
                        ),
                      ],
                    ),
                  ),
                ),
              ],
            ),
          ),
          Positioned(
            left: 16,
            right: 16,
            bottom: 20,
            child: Row(
              children: [
                SizedBox(
                  width: 664,
                  child: Row(
                    children: [
                      SizedBox(
                        width: 84,
                        child: _StepNavButton(
                          label: text('settings.photo.guide.prev'),
                          forward: false,
                          enabled: step > 0,
                          onTap: () => _jumpTo(step - 1, play: !_paused),
                        ),
                      ),
                      const SizedBox(width: 14),
                      Expanded(
                        child: KeyCap(
                          finished || _paused
                              ? text('settings.photo.guide.play')
                              : text('settings.photo.guide.pause'),
                          size: KeySize.plain,
                          tone: KeyTone.normal,
                          strong: true,
                          onTap: _togglePlay,
                        ),
                      ),
                      const SizedBox(width: 14),
                      SizedBox(
                        width: 84,
                        child: _StepNavButton(
                          label: text('settings.photo.guide.next'),
                          forward: true,
                          enabled: step < _sceneCount - 1,
                          onTap: () => _jumpTo(step + 1, play: !_paused),
                        ),
                      ),
                    ],
                  ),
                ),
                const SizedBox(width: 16),
                SizedBox(
                  width: 424,
                  child: Row(
                    children: [
                      SizedBox(
                        width: 176,
                        child: KeyCap(
                          text('settings.photo.guide.replay'),
                          size: KeySize.plain,
                          tone: KeyTone.tonal,
                          onTap: _replay,
                        ),
                      ),
                      const SizedBox(width: 14),
                      Expanded(
                        child: KeyCap(
                          text('settings.photo.guide.done'),
                          size: KeySize.plain,
                          tone: KeyTone.hot,
                          onTap: _close,
                        ),
                      ),
                    ],
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class _StepCaption extends StatefulWidget {
  const _StepCaption({required this.child});

  final Widget child;

  @override
  State<_StepCaption> createState() => _StepCaptionState();
}

class _StepCaptionState extends State<_StepCaption> {
  late Widget _shown = widget.child;

  @override
  void didUpdateWidget(_StepCaption oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (_shown.key == widget.child.key) {
      _shown = widget.child;
    }
  }

  @override
  Widget build(BuildContext context) {
    final changing = _shown.key != widget.child.key;
    return AnimatedOpacity(
      opacity: changing ? 0 : 1,
      duration: Time.text ~/ 2,
      curve: changing ? Curve$.out : Curve$.cubic,
      onEnd: changing ? () => setState(() => _shown = widget.child) : null,
      child: _shown,
    );
  }
}

class _StepNavButton extends StatelessWidget {
  const _StepNavButton({
    required this.label,
    required this.forward,
    required this.enabled,
    required this.onTap,
  });

  final String label;
  final bool forward;
  final bool enabled;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => Dim(
    dim: !enabled,
    child: Slab(
      kind: keyKind(context, depth: Depth.key, strong: true),
      width: 84,
      height: KeySize.plain.height,
      label: label,
      onTap: enabled ? onTap : null,
      child: Center(
        child: RotatedBox(
          quarterTurns: forward ? 2 : 0,
          child: const DrawnIcon(Drawn.back, size: 28),
        ),
      ),
    ),
  );
}

class _StepTile extends StatelessWidget {
  const _StepTile({
    required this.index,
    required this.active,
    required this.title,
    required this.brief,
    required this.onTap,
  });

  final int index;
  final bool active;
  final String title;
  final String brief;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    return Pressable(
      radius: panelRadius,
      label: '${index + 1}. $title',
      selected: active,
      onTap: onTap,
      builder: (context, hover, down) => AnimatedContainer(
        duration: Time.hover,
        curve: Curve$.cubic,
        height: 120,
        padding: const EdgeInsets.fromLTRB(18, 14, 18, 14),
        decoration: BoxDecoration(
          color: active
              ? tones.container
              : (hover ? tones.tonal : tones.surface),
          borderRadius: BorderRadius.circular(panelRadius),
          border: Border.all(
            color: active ? tones.primary : tones.line,
            width: active ? 2.5 : 1,
          ),
        ),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                AnimatedContainer(
                  duration: Time.hover,
                  curve: Curve$.cubic,
                  width: 28,
                  height: 28,
                  alignment: Alignment.center,
                  decoration: BoxDecoration(
                    color: active ? tones.primary : tones.well,
                    borderRadius: BorderRadius.circular(8),
                  ),
                  child: FitText(
                    '${index + 1}',
                    size: 16,
                    color: active ? tones.onPrimary : tones.label,
                  ),
                ),
                const SizedBox(width: 10),
                Expanded(
                  child: FitText(
                    title,
                    size: 21,
                    color: active
                        ? (tones.dark ? tones.onContainer : tones.on)
                        : tones.on,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 8),
            Expanded(
              child: FitText(
                brief,
                size: 16,
                lines: 2,
                height: 1.32,
                color: active ? tones.onContainer : tones.label,
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _ProgressBar extends StatelessWidget {
  const _ProgressBar({
    required this.clock,
    required this.tones,
    required this.onSelect,
  });

  final Animation<double> clock;
  final Tones tones;
  final ValueChanged<int> onSelect;

  @override
  Widget build(BuildContext context) => AnimatedBuilder(
    animation: clock,
    builder: (context, _) {
      final progress = clock.value * _sceneCount;
      return Row(
        children: [
          for (var i = 0; i < _sceneCount; i++) ...[
            if (i > 0) const SizedBox(width: 8),
            Expanded(
              child: GestureDetector(
                behavior: HitTestBehavior.opaque,
                onTap: () => onSelect(i),
                child: Padding(
                  padding: const EdgeInsets.symmetric(vertical: 4),
                  child: ClipRRect(
                    borderRadius: BorderRadius.circular(4),
                    child: SizedBox(
                      height: 7,
                      child: Stack(
                        fit: StackFit.expand,
                        children: [
                          ColoredBox(color: tones.well),
                          FractionallySizedBox(
                            alignment: Alignment.centerLeft,
                            widthFactor: (progress - i).clamp(0.0, 1.0),
                            child: ColoredBox(color: tones.primary),
                          ),
                        ],
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ],
        ],
      );
    },
  );
}
