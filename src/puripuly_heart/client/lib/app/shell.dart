import 'dart:ui' as ui;

import 'package:flutter/rendering.dart';
import 'package:flutter/widgets.dart';

import '../core/link.dart';
import '../first_run/first_run.dart';
import '../screens/screens.dart';
import '../ui/fit_text.dart';
import '../ui/fonts.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/press.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'covers.dart';
import 'keys.dart';
import 'model.dart';
import 'nav.dart';
import 'stage.dart';
import 'toasts.dart';

class AppWindow extends StatefulWidget {
  const AppWindow({super.key, required this.model});

  final AppModel model;

  @override
  State<AppWindow> createState() => _AppWindowState();
}

class _AppWindowState extends State<AppWindow>
    with SingleTickerProviderStateMixin {
  final _root = GlobalKey();
  final _picture = GlobalKey();
  late final _keys = AppKeys(widget.model)..attach();
  late final _fade = AnimationController(vsync: this, duration: Time.theme)
    ..addStatusListener((status) {
      if (status == AnimationStatus.completed) {
        setState(() {
          _before?.dispose();
          _before = null;
        });
      }
    });
  ui.Image? _before;

  @override
  void initState() {
    super.initState();
    _keys;
    widget.model.dark.addListener(_themeChanged);
    widget.model.core.catalog.addListener(_localeChanged);
  }

  void _themeChanged() {
    final boundary =
        _picture.currentContext!.findRenderObject()! as RenderRepaintBoundary;
    setState(() {
      _before?.dispose();
      _before = boundary.toImageSync(
        pixelRatio: View.of(context).devicePixelRatio,
      );
    });
    _fade.forward(from: 0);
  }

  void _localeChanged() {
    loadUiFont(widget.model.text.locale);
    setState(() {});
  }

  @override
  void dispose() {
    widget.model.dark.removeListener(_themeChanged);
    widget.model.core.catalog.removeListener(_localeChanged);
    _keys.detach();
    _fade.dispose();
    _before?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final model = widget.model;
    final tones = model.dark.value ? Tones.night : Tones.light;
    return WidgetsApp(
      color: const Color(0xFFFF6B6B),
      debugShowCheckedModeBanner: false,
      builder: (context, _) => MediaQuery.withNoTextScaling(
        child: Overlay.wrap(
          child: Stack(
            fit: StackFit.expand,
            children: [
              RepaintBoundary(
                key: _picture,
                child: FittedBox(
                  child: SizedBox(
                    width: designWidth,
                    height: designHeight,
                    child: ClipRRect(
                      borderRadius: BorderRadius.circular(windowRadius),
                      child: TonesScope(
                        tones: tones,
                        child: AppScope(
                          model: model,
                          child: AppRoot(
                            root: _root,
                            child: DefaultTextStyle(
                              style: uiTextStyle(model.text.locale, tones.on),
                              child: Ink(
                                color: tones.on,
                                child: ColoredBox(
                                  color: tones.bg,
                                  child: FocusScope(
                                    autofocus: true,
                                    child: KeyedSubtree(
                                      key: _root,
                                      child: const _Window(),
                                    ),
                                  ),
                                ),
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              ),
              if (_before case final before?)
                IgnorePointer(
                  child: FadeTransition(
                    opacity: ReverseAnimation(_fade),
                    child: RawImage(image: before, fit: BoxFit.fill),
                  ),
                ),
            ],
          ),
        ),
      ),
    );
  }
}

class _Window extends StatefulWidget {
  const _Window();

  @override
  State<_Window> createState() => _WindowState();
}

class _WindowState extends State<_Window> {
  final _dashboard = GlobalKey();

  @override
  Widget build(BuildContext context) => ValueListenableBuilder(
    valueListenable: context.app.firstRun,
    builder: (context, first, child) => Stack(
      fit: StackFit.expand,
      children: [
        ExcludeFocus(excluding: first, child: child!),
        if (first) FirstRun(dashboard: _dashboard),
      ],
    ),
    child: RepaintBoundary(
      key: _dashboard,
      child: const Stack(
        fit: StackFit.expand,
        children: [
          Positioned(
            left: contentLeft,
            top: contentTop,
            width: contentWidth,
            height: contentHeight,
            child: OverflowBox(
              maxWidth: contentWidth,
              maxHeight: contentHeight,
              child: _FoldAway(child: Stage(builder: buildScreen)),
            ),
          ),
          Positioned(left: 0, right: 0, top: 0, child: _Mask()),
          Positioned(left: 0, right: 0, top: 0, height: 48, child: DragArea()),
          Positioned(
            left: 0,
            right: 0,
            bottom: 0,
            height: barHeight,
            child: _BottomBar(),
          ),
          Positioned(
            left: 0,
            right: 0,
            bottom: 0,
            height: barHeight,
            child: ToastBar(),
          ),
          CoverLayer(),
          Positioned(right: 0, top: 0, child: _TitleKeys()),
        ],
      ),
    ),
  );
}

class _FoldAway extends StatelessWidget {
  const _FoldAway({required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) {
    final nav = context.app.nav;
    return GestureDetector(
      behavior: HitTestBehavior.translucent,
      onTap: () => nav.setFold(null),
      child: child,
    );
  }
}

class _Mask extends StatelessWidget {
  const _Mask();

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: context.app.nav,
    builder: (context, _) => context.app.nav.place.pages > 1
        ? ColoredBox(
            color: Tones.of(context).bg,
            child: const SizedBox(height: 56),
          )
        : const SizedBox(),
  );
}

class _TitleKeys extends StatelessWidget {
  const _TitleKeys();

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: context.app.nav,
    builder: (context, _) {
      final nav = context.app.nav;
      final tones = Tones.of(context);
      final ink = switch (nav.top?.page.tone) {
        CoverTone.warn => tones.onWarn,
        CoverTone.hot => tones.onActive,
        null when nav.place == Place.about => tones.onActive,
        _ => null,
      };
      return TitleKeys(ink: ink);
    },
  );
}

class TitleKeys extends StatelessWidget {
  const TitleKeys({super.key, this.ink, this.leading});

  final Color? ink;
  final Widget? leading;

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    final tones = Tones.of(context);
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        ?leading,
        TitleKey(
          tones.dark ? Icons$.lightMode : Icons$.darkMode,
          ink: ink,
          onTap: app.toggleTheme,
        ),
        TitleKey(Icons$.minimize, ink: ink, onTap: app.window.minimize),
        TitleKey(
          Icons$.close,
          ink: ink ?? tones.primary,
          onTap: app.leave,
          leave: true,
        ),
      ],
    );
  }
}

class TitleKey extends StatelessWidget {
  const TitleKey(
    this.icon, {
    super.key,
    required this.onTap,
    this.ink,
    this.label,
    this.leave = false,
  });

  final IconData icon;
  final VoidCallback onTap;
  final Color? ink;
  final String? label;
  final bool leave;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    return Pressable(
      onTap: onTap,
      focusable: false,
      label: label,
      builder: (context, hover, down) => AnimatedContainer(
        duration: const Duration(milliseconds: 150),
        curve: Curves.easeOut,
        width: 46,
        height: 48,
        alignment: Alignment.center,
        color: leave && hover
            ? tones.primary
            : tones.primary.withValues(alpha: 0),
        child: Transform.scale(
          scale: down ? .92 : 1,
          child: InkFade(
            color: hover
                ? (leave ? tones.onPrimary : ink ?? tones.on)
                : ink ?? tones.label,
            child: Glyph(icon, size: 18),
          ),
        ),
      ),
    );
  }
}

class _BottomBar extends StatelessWidget {
  const _BottomBar();

  static const _places = [Place.dash, Place.chat, Place.hub, Place.about];
  static const _icons = [
    Icons$.dashboard,
    Icons$.chat,
    Icons$.settings,
    Icons$.about,
  ];

  @override
  Widget build(BuildContext context) {
    final nav = context.app.nav;
    final tones = Tones.of(context);
    return ListenableBuilder(
      listenable: nav,
      builder: (context, _) => DecoratedBox(
        decoration: BoxDecoration(
          color: tones.bg,
          border: Border(top: BorderSide(color: tones.line)),
        ),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            for (final (index, place) in _places.indexed)
              Expanded(
                child: _Tab(
                  icon: index == 2 && nav.place.inSettings
                      ? Icons$.back
                      : _icons[index],
                  first: index == 0,
                  chosen: nav.place.tab == index,
                  back: index == 2 && nav.place.inSettings,
                  onTap: () {
                    if (nav.place != place) {
                      nav.go(place);
                    }
                  },
                ),
              ),
          ],
        ),
      ),
    );
  }
}

class _Tab extends StatefulWidget {
  const _Tab({
    required this.icon,
    required this.first,
    required this.chosen,
    required this.back,
    required this.onTap,
  });

  final IconData icon;
  final bool first;
  final bool chosen;
  final bool back;
  final VoidCallback onTap;

  @override
  State<_Tab> createState() => _TabState();
}

class _TabState extends State<_Tab> with SingleTickerProviderStateMixin {
  late final _pop = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 230),
    value: 1,
  );

  @override
  void didUpdateWidget(_Tab old) {
    super.didUpdateWidget(old);
    if (old.icon != widget.icon || (!old.chosen && widget.chosen)) {
      _pop.forward(from: 0);
    }
  }

  @override
  void dispose() {
    _pop.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    return Pressable(
      onTap: widget.onTap,
      focusable: false,
      builder: (context, hover, down) => AnimatedContainer(
        duration: const Duration(milliseconds: 150),
        decoration: BoxDecoration(
          color: widget.back
              ? (hover ? tones.skin : tones.container)
              : tones.bg.withValues(alpha: 0),
          border: widget.first
              ? null
              : Border(left: BorderSide(color: tones.line)),
        ),
        alignment: Alignment.center,
        child: ScaleTransition(
          scale: _pop.drive(
            Tween(begin: .86, end: 1.0).chain(CurveTween(curve: Curve$.back)),
          ),
          child: InkFade(
            color: widget.back
                ? tones.onContainer
                : (widget.chosen || hover ? tones.primary : tones.label),
            child: Glyph(widget.icon, size: widget.back ? 34 : 30),
          ),
        ),
      ),
    );
  }
}

class ToastBar extends StatefulWidget {
  const ToastBar({super.key});

  @override
  State<ToastBar> createState() => _ToastBarState();
}

class _ToastBarState extends State<ToastBar>
    with SingleTickerProviderStateMixin {
  late final _rise = AnimationController(
    vsync: this,
    duration: Time.move,
    reverseDuration: const Duration(milliseconds: 160),
  );
  late final AppModel _app = context.app;
  Toast? _shown;

  @override
  void initState() {
    super.initState();
    _app.toasts.addListener(_changed);
    _app.core.phase.addListener(_changed);
    _changed();
  }

  @override
  void dispose() {
    _app.toasts.removeListener(_changed);
    _app.core.phase.removeListener(_changed);
    _rise.dispose();
    super.dispose();
  }

  Toast? get _wanted {
    final app = context.app;
    if (app.core.phase.value == LinkPhase.failed) {
      return Toast(
        id: 'core.failed',
        text: () => app.text('core.failed'),
        tone: ToastTone.warn,
        action: () =>
            app.text('settings.overlay.desktop.recovery.action.retry'),
        onAction: app.start,
      );
    }
    return app.toasts.current;
  }

  void _changed() {
    final wanted = _wanted;
    if (wanted == null) {
      _rise.reverse().then((_) {
        if (mounted && _wanted == null) {
          setState(() => _shown = null);
        }
      });
      return;
    }
    final fresh = wanted.id != _shown?.id;
    setState(() => _shown = wanted);
    fresh ? _rise.forward(from: 0) : _rise.forward();
  }

  @override
  Widget build(BuildContext context) {
    final toast = _shown;
    if (toast == null) {
      return const SizedBox();
    }
    final app = context.app;
    final tones = Tones.of(context);
    final (face, ink) = switch (toast.tone) {
      ToastTone.plain => (tones.container, tones.onContainer),
      ToastTone.hot => (tones.active, tones.onActive),
      ToastTone.warn => (tones.warn, tones.onWarn),
    };
    return ClipRect(
      child: SlideTransition(
        position: _rise.drive(
          Tween(
            begin: const Offset(0, 1),
            end: Offset.zero,
          ).chain(CurveTween(curve: Curve$.back)),
        ),
        child: OverflowBox(
          maxHeight: barHeight + 20,
          minHeight: barHeight + 20,
          alignment: Alignment.topCenter,
          child: ColoredBox(
            color: face,
            child: Padding(
              padding: const EdgeInsets.fromLTRB(28, 0, 28, 20),
              child: Ink(
                color: ink,
                child: Row(
                  children: [
                    Expanded(
                      child: FitText(
                        toast.text(),
                        size: 26,
                        lines: 2,
                        height: 1.2,
                      ),
                    ),
                    if (toast.action case final action?) ...[
                      const SizedBox(width: 24),
                      ConstrainedBox(
                        constraints: const BoxConstraints(maxWidth: 420),
                        child: IntrinsicWidth(
                          child: KeyCap(
                            action(),
                            height: 50,
                            tone: toast.tone == ToastTone.hot
                                ? KeyTone.go
                                : KeyTone.normal,
                            onTap: () {
                              toast.onAction?.call();
                              app.toasts.dismiss();
                            },
                          ),
                        ),
                      ),
                    ],
                    if (toast.id != 'core.failed') ...[
                      const SizedBox(width: 24),
                      Pressable(
                        onTap: app.toasts.dismiss,
                        focusable: false,
                        builder: (context, hover, down) => Opacity(
                          opacity: hover ? .7 : 1,
                          child: const DrawnIcon(Drawn.cross, size: 28),
                        ),
                      ),
                    ],
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}
