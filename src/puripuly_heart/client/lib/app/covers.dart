import 'package:flutter/widgets.dart';

import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/press.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'model.dart';
import 'nav.dart';
import 'stage.dart';

const sheetLeft = 136.0;

class CoverScope extends InheritedWidget {
  const CoverScope({super.key, required this.cover, required super.child});

  final OpenCover cover;

  static OpenCover of(BuildContext context) =>
      context.getInheritedWidgetOfExactType<CoverScope>()!.cover;

  static bool isOpen(BuildContext context) =>
      context.app.nav.covers.contains(of(context));

  @override
  bool updateShouldNotify(CoverScope oldWidget) => false;
}

class Shut extends StatelessWidget {
  const Shut({super.key, required this.shut, required this.child});

  final bool shut;
  final Widget child;

  @override
  Widget build(BuildContext context) => ExcludeSemantics(
    excluding: shut,
    child: ExcludeFocus(excluding: shut, child: child),
  );
}

class CoverLayer extends StatelessWidget {
  const CoverLayer({super.key});

  @override
  Widget build(BuildContext context) {
    final nav = context.app.nav;
    return ListenableBuilder(
      listenable: nav,
      builder: (context, _) {
        final layers = [...nav.covers, ...nav.leaving]
          ..sort((a, b) => a.layer - b.layer);
        return Stack(
          fit: StackFit.expand,
          children: [
            for (final cover in layers)
              Shut(
                key: cover.key,
                shut: !identical(cover, nav.top),
                child: _CoverView(
                  cover: cover,
                  open: !nav.leaving.contains(cover),
                  top: identical(cover, nav.top),
                ),
              ),
          ],
        );
      },
    );
  }
}

class _CoverView extends StatefulWidget {
  const _CoverView({
    required this.cover,
    required this.open,
    required this.top,
  });

  final OpenCover cover;
  final bool open;
  final bool top;

  @override
  State<_CoverView> createState() => _CoverViewState();
}

class _CoverViewState extends State<_CoverView> with TickerProviderStateMixin {
  static const _start = Rect.fromLTWH(468, 385, 200, 80);
  static const _window = Rect.fromLTWH(0, 0, designWidth, designHeight);

  static const _fade = Duration(milliseconds: 150);

  late final bool _bare = widget.cover.page.bare;
  late final _opening = AnimationController(
    vsync: this,
    duration: _bare ? _fade : const Duration(milliseconds: 460),
  );
  late final _closing = AnimationController(
    vsync: this,
    duration: _bare ? _fade : const Duration(milliseconds: 440),
  );
  final _focus = FocusScopeNode(debugLabel: 'cover');

  @override
  void initState() {
    super.initState();
    _opening.forward();
    _closing.addStatusListener((status) {
      if (status == AnimationStatus.completed) {
        context.app.nav.left(widget.cover);
      }
    });
    if (widget.top) {
      _takeFocus();
    }
  }

  void _takeFocus() => WidgetsBinding.instance.addPostFrameCallback((_) {
    if (mounted && widget.top && !_focus.hasFocus) {
      _focus.requestFocus();
    }
  });

  @override
  void didUpdateWidget(_CoverView old) {
    super.didUpdateWidget(old);
    if (old.open && !widget.open) {
      _closing.forward();
    }
    if (widget.top && !old.top) {
      _takeFocus();
    }
  }

  @override
  void dispose() {
    _opening.dispose();
    _closing.dispose();
    _focus.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final page = widget.cover.page;
    if (_bare) {
      return IgnorePointer(
        ignoring: !widget.open,
        child: FadeTransition(
          opacity: _opening,
          child: FadeTransition(
            opacity: ReverseAnimation(_closing),
            child: FocusScope(
              node: _focus,
              child: CoverScope(
                cover: widget.cover,
                child: ClipRRect(
                  borderRadius: BorderRadius.circular(windowRadius),
                  child: Builder(builder: page.build),
                ),
              ),
            ),
          ),
        ),
      );
    }
    final tones = Tones.of(context);
    final (tone, ink) = switch (page.tone) {
      CoverTone.warn => (tones.warn, tones.onWarn),
      CoverTone.hot => (tones.active, tones.onActive),
      CoverTone.plain => (tones.bg, tones.on),
    };
    final origin = widget.cover.origin;
    final face = origin?.face;
    final start = face == null || face.a == 0 ? tone : face;
    return IgnorePointer(
      ignoring: !widget.open,
      child: ShakeOn(
        signal: widget.cover.shake,
        child: Stack(
          fit: StackFit.expand,
          children: [
            CustomPaint(
              painter: _FloodPainter(
                opening: _opening,
                closing: _closing,
                from: origin?.rect ?? _start,
                to: _window,
                radius: origin?.radius ?? panelRadius,
                start: start,
                middle: page.keepsPlainStart ? null : tones.container,
                end: tone,
                wash: widget.cover.washed ? tones.active : null,
              ),
            ),
            FadeTransition(
              opacity: _opening.drive(CurveTween(curve: const Interval(.4, 1))),
              child: FadeTransition(
                opacity: _closing.drive(
                  Tween(
                    begin: 1.0,
                    end: 0.0,
                  ).chain(CurveTween(curve: const Interval(0, 120 / 440))),
                ),
                child: FocusScope(
                  node: _focus,
                  child: CoverScope(
                    cover: widget.cover,
                    child: InSheet(
                      child: Ink(
                        color: ink,
                        child: EnterScope(
                          hold: const Duration(milliseconds: 160),
                          fromPress: false,
                          child: _Settling(
                            opening: _opening,
                            child: Stack(
                              fit: StackFit.expand,
                              children: [
                                const Positioned(
                                  left: 0,
                                  right: 0,
                                  top: 0,
                                  height: 100,
                                  child: DragArea(),
                                ),
                                Builder(builder: page.build),
                                if (page.strip)
                                  _Strip(
                                    opening: _opening,
                                    warm: page.tone == CoverTone.warn,
                                  ),
                              ],
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

class _FloodPainter extends CustomPainter {
  _FloodPainter({
    required this.opening,
    required this.closing,
    required this.from,
    required this.to,
    required this.radius,
    required this.start,
    required this.middle,
    required this.end,
    required this.wash,
  }) : super(repaint: Listenable.merge([opening, closing]));

  final Animation<double> opening;
  final Animation<double> closing;
  final Rect from;
  final Rect to;
  final double radius;
  final Color start;
  final Color? middle;
  final Color end;
  final Color? wash;

  @override
  void paint(Canvas canvas, Size size) {
    final double share;
    final Color color;
    if (closing.value > 0) {
      final t = Curve$.cubic.transform(
        ((closing.value * 440 - 60) / 380).clamp(0, 1),
      );
      share = 1 - t;
      color = wash ?? Color.lerp(end, start, t)!;
    } else {
      share = Curve$.cubic.transform((opening.value * 460 / 440).clamp(0, 1));
      final middle = this.middle;
      color = middle == null
          ? Color.lerp(start, end, share)!
          : share < .4
          ? Color.lerp(start, middle, share / .4)!
          : Color.lerp(middle, end, (share - .4) / .6)!;
    }
    canvas.drawRRect(
      RRect.fromRectAndRadius(
        Rect.lerp(from, to, share)!,
        Radius.circular(radius + (windowRadius - radius) * share),
      ),
      Paint()..color = color,
    );
  }

  @override
  bool shouldRepaint(_FloodPainter old) =>
      old.start != start ||
      old.middle != middle ||
      old.end != end ||
      old.wash != wash;
}

class _Settling extends StatelessWidget {
  const _Settling({required this.opening, required this.child});

  final Animation<double> opening;
  final Widget child;

  @override
  Widget build(BuildContext context) => AnimatedBuilder(
    animation: opening,
    child: child,
    builder: (context, child) =>
        AbsorbPointer(absorbing: opening.value < .5, child: child),
  );
}

class _Strip extends StatelessWidget {
  const _Strip({required this.opening, required this.warm});

  final Animation<double> opening;
  final bool warm;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    final face = warm ? deepen(tones.warn, .84) : tones.tonal;
    return Align(
      alignment: Alignment.centerLeft,
      child: AnimatedBuilder(
        animation: opening,
        builder: (context, child) {
          final t = Curve$.cubic.transform(
            ((opening.value * 460 - 120) / 320).clamp(0, 1),
          );
          return Opacity(
            opacity: t,
            child: Transform.translate(
              offset: Offset(-88 * (1 - t), 0),
              child: child,
            ),
          );
        },
        child: Pressable(
          focusable: false,
          label: context.app.text('agent_chat.back'),
          onTap: context.app.nav.close,
          builder: (context, hover, down) => AnimatedContainer(
            duration: Time.hover,
            curve: Curve$.out,
            width: down ? 80 : (hover ? 104 : 88),
            height: designHeight,
            decoration: BoxDecoration(
              color: down && !warm ? tones.edge : face,
              borderRadius: const BorderRadius.horizontal(
                left: Radius.circular(windowRadius),
              ),
            ),
            alignment: Alignment.center,
            child: InkFade(
              color: warm
                  ? tones.onWarn
                  : (hover ? tones.primary : tones.label),
              child: const DrawnIcon(Drawn.back, size: 44),
            ),
          ),
        ),
      ),
    );
  }
}

class DragArea extends StatelessWidget {
  const DragArea({super.key});

  @override
  Widget build(BuildContext context) => GestureDetector(
    behavior: HitTestBehavior.opaque,
    onPanStart: (_) => context.app.window.drag(),
  );
}

class SheetTop extends StatelessWidget {
  const SheetTop({super.key, required this.child, this.right = 160});

  SheetTop.words(String words, {super.key, this.right = 160})
    : child = FitText(words, size: 44);

  final Widget child;
  final double right;

  @override
  Widget build(BuildContext context) => Positioned(
    left: sheetLeft,
    right: right,
    top: 24,
    height: 76,
    child: IgnorePointer(
      ignoring: child is FitText,
      child: Align(alignment: Alignment.centerLeft, child: child),
    ),
  );
}

class SheetBody extends StatelessWidget {
  const SheetBody({
    super.key,
    required this.child,
    this.top = 118,
    this.bottom = 34,
    this.left = sheetLeft,
    this.right = 64,
  });

  final Widget child;
  final double top;
  final double bottom;
  final double left;
  final double right;

  @override
  Widget build(BuildContext context) => Positioned(
    left: left,
    right: right,
    top: top,
    bottom: bottom,
    child: child,
  );
}
