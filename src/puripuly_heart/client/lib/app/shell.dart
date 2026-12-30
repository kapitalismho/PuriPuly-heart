import 'dart:ui' as ui;

import 'package:flutter/rendering.dart';
import 'package:flutter/widgets.dart';

import '../core/link.dart';
import '../first_run/first_run.dart';
import '../first_run/loading.dart';
import '../screens/hub.dart';
import '../screens/screens.dart';
import '../ui/fit_text.dart';
import '../ui/fonts.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/press.dart';
import '../ui/rise.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'covers.dart';
import 'keys.dart';
import 'model.dart';
import 'nav.dart';
import 'passage.dart';
import 'preview.dart';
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
                  alignment: Alignment.topLeft,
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
                                      child: model.panel
                                          ? ValueListenableBuilder(
                                              valueListenable: model.setupOnPc,
                                              builder: (context, setup, _) =>
                                                  setup
                                                  ? Center(
                                                      child: Text(
                                                        model.text(
                                                          'steamvr.setup',
                                                        ),
                                                      ),
                                                    )
                                                  : const _Window(),
                                            )
                                          : const _Window(),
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

class _WindowState extends State<_Window> with SingleTickerProviderStateMixin {
  final _dashboard = GlobalKey();
  final _stage = GlobalKey<StageState>();
  late final _passage = Passage(
    vsync: this,
    open: context.app.intro.value != null,
  );

  @override
  void dispose() {
    _passage.shown.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) =>
      PassageScope(passage: _passage, child: _layers(context));

  Widget _layers(BuildContext context) => ListenableBuilder(
    listenable: Listenable.merge([context.app.intro, context.app.waiting]),
    builder: (context, child) {
      final intro = context.app.intro.value;
      return Stack(
        fit: StackFit.expand,
        children: [
          Shut(shut: context.app.shut, child: child!),
          if (intro != null && !context.app.waiting.value)
            FirstRun(
              dashboard: _dashboard,
              returning: intro == Intro.returning,
            ),
          const LoadingCover(),
          _OverBar(raised: intro == null),
        ],
      );
    },
    child: RepaintBoundary(
      key: _dashboard,
      child: Listener(
        behavior: HitTestBehavior.translucent,
        onPointerSignal: (event) => _stage.currentState!.signal(event),
        onPointerPanZoomStart: (event) => _stage.currentState!.grip(event),
        onPointerPanZoomUpdate: (event) => _stage.currentState!.glide(event),
        child: Stack(
          fit: StackFit.expand,
          children: [
            _Behind(
              child: Stack(
                fit: StackFit.expand,
                children: [
                  Positioned(
                    left: contentLeft,
                    top: contentTop,
                    width: contentWidth,
                    height: contentHeight + deckHang,
                    child: _FoldAway(
                      child: Stage(key: _stage, builder: buildScreen),
                    ),
                  ),
                  const Positioned(left: 0, right: 0, top: 0, child: _Mask()),
                  const Positioned(
                    left: 0,
                    right: 0,
                    top: 0,
                    height: titleKeySize,
                    child: DragArea(),
                  ),
                  Positioned(
                    left: 0,
                    top: 0,
                    child: _SettingsKeys(
                      onNext: (place) => _stage.currentState!.slideTo(
                        place,
                        const Offset(120, 0),
                        Time.turn,
                      ),
                    ),
                  ),
                  const _Bar(child: _SinkAway(child: _BottomBar())),
                  const _Bar(child: ToastBar(over: false)),
                ],
              ),
            ),
            const CoverLayer(),
            const Positioned(right: 0, top: 0, child: _TitleKeys()),
          ],
        ),
      ),
    ),
  );
}

class _OverBar extends StatelessWidget {
  const _OverBar({required this.raised});

  final bool raised;

  @override
  Widget build(BuildContext context) => ValueListenableBuilder(
    valueListenable: context.app.core.phase,
    child: const ToastBar(over: true),
    builder: (context, phase, child) => Positioned(
      left: 0,
      right: 0,
      bottom: raised && phase == LinkPhase.failed ? barHeight : 0,
      height: barHeight,
      child: child!,
    ),
  );
}

class _Bar extends StatelessWidget {
  const _Bar({required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) =>
      Positioned(left: 0, right: 0, bottom: 0, height: barHeight, child: child);
}

class _Behind extends StatelessWidget {
  const _Behind({required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) {
    final nav = context.app.nav;
    return ListenableBuilder(
      listenable: nav,
      child: child,
      builder: (context, child) =>
          Shut(shut: nav.covers.isNotEmpty, child: child!),
    );
  }
}

class _SinkAway extends StatelessWidget {
  const _SinkAway({required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) {
    final nav = context.app.nav;
    final passage = Passage.of(context);
    return AnimatedBuilder(
      animation: Listenable.merge([passage.shown, nav]),
      child: child,
      builder: (context, child) => Transform.translate(
        offset: Offset(
          0,
          nav.place == Place.about
              ? (barHeight + 10) * passage.part(60, 200, Curves.easeIn)
              : 0,
        ),
        child: child,
      ),
    );
  }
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
    builder: (context, _) => context.app.nav.place != Place.about
        ? ColoredBox(
            color: Tones.of(context).bg,
            child: const SizedBox(height: 56),
          )
        : const SizedBox(),
  );
}

class _SettingsKeys extends StatelessWidget {
  const _SettingsKeys({required this.onNext});

  final ValueChanged<Place> onNext;

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    final nav = app.nav;
    return ListenableBuilder(
      listenable: nav,
      builder: (context, _) {
        if (!nav.place.inSettings || nav.top != null) {
          return const SizedBox.shrink();
        }
        final index = hubPlaces.indexWhere((tile) => tile.$1 == nav.place);
        final (next, label, _) = hubPlaces[(index + 1) % hubPlaces.length];
        return Row(
          mainAxisSize: MainAxisSize.min,
          children: [
            Rise(
              duration: Time.hover,
              curve: Curve$.cubic,
              child: TitleKey(
                Icons$.back,
                label: app.text('nav.settings'),
                onTap: () => nav.go(Place.hub),
              ),
            ),
            Rise(
              duration: Time.hover,
              delay: const Duration(milliseconds: 22),
              curve: Curve$.cubic,
              child: RotatedBox(
                quarterTurns: 2,
                child: TitleKey(
                  Icons$.back,
                  label: app.text(label),
                  onTap: () => onNext(next),
                ),
              ),
            ),
          ],
        );
      },
    );
  }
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
      final preview = context.app.preview;
      return TitleKeys(
        ink: ink,
        leading: preview == null ? null : _PreviewKeys(preview, ink: ink),
      );
    },
  );
}

class _PreviewKeys extends StatelessWidget {
  const _PreviewKeys(this.preview, {required this.ink});

  final Preview preview;
  final Color? ink;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    Widget key(String word, VoidCallback onTap, {bool on = false}) =>
        WordButton(
          onTap: onTap,
          focusable: false,
          label: word,
          ink: ink ?? (on ? tones.primary : tones.label),
          builder: (context, hover, down) => Container(
            height: titleKeySize,
            padding: const EdgeInsets.symmetric(horizontal: 10),
            alignment: Alignment.center,
            child: FitText(word, size: 16),
          ),
        );
    return ListenableBuilder(
      listenable: preview,
      builder: (context, _) => Row(
        children: [
          if (preview.staged) key('NEXT', preview.next, on: true),
          key('DBG', preview.toggle, on: preview.staged),
        ],
      ),
    );
  }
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
          label: app.text(
            tones.dark ? 'theme.switch_to_light' : 'theme.switch_to_dark',
          ),
          onTap: app.toggleTheme,
        ),
        if (!app.panel)
          TitleKey(
            Icons$.minimize,
            ink: ink,
            label: app.text('window.minimize'),
            onTap: app.window.minimize,
          ),
        if (!app.panel)
          TitleKey(
            Icons$.close,
            ink: ink ?? tones.primary,
            label: app.text('window.close'),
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
    this.hoverInk,
    required this.label,
    this.leave = false,
  });

  final IconData icon;
  final VoidCallback onTap;
  final Color? ink;
  final Color? hoverInk;
  final String label;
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
        width: titleKeySize,
        height: titleKeySize,
        alignment: Alignment.center,
        color: leave && hover
            ? tones.primary
            : tones.primary.withValues(alpha: 0),
        child: Transform.scale(
          scale: down ? .92 : 1,
          child: InkFade(
            color: hover
                ? (leave ? tones.onPrimary : hoverInk ?? ink ?? tones.on)
                : ink ?? tones.label,
            child: AnimatedSwitcher(
              duration: Time.hover,
              reverseDuration: Duration.zero,
              switchInCurve: Curve$.cubic,
              transitionBuilder: (child, shown) => FadeTransition(
                opacity: shown,
                child: SlideTransition(
                  position: shown.drive(
                    Tween(begin: const Offset(0, .25), end: Offset.zero),
                  ),
                  child: child,
                ),
              ),
              child: Glyph(icon, key: ValueKey(icon), size: 20),
            ),
          ),
        ),
      ),
    );
  }
}

class _BottomBar extends StatelessWidget {
  const _BottomBar();

  static const _places = [Place.dash, Place.chat, Place.hub, Place.about];
  static const _names = [
    'nav.dashboard',
    'agent_chat.ask_puri',
    'nav.settings',
    'nav.about',
  ];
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
      builder: (context, _) => Container(
        decoration: BoxDecoration(
          color: tones.bg,
          border: Border(top: BorderSide(color: tones.line)),
        ),
        padding: const EdgeInsets.only(top: 1),
        child: Row(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            for (final (index, place) in _places.indexed)
              Expanded(
                child: _Tab(
                  icon: index == 2 && nav.place.inSettings
                      ? Icons$.back
                      : _icons[index],
                  name: context.app.text(_names[index]),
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
    required this.name,
    required this.first,
    required this.chosen,
    required this.back,
    required this.onTap,
  });

  final IconData icon;
  final String name;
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

  static final _settle = Tween(
    begin: .84,
    end: 1.0,
  ).chain(CurveTween(curve: Curve$.back));
  static final _bounce = TweenSequence([
    TweenSequenceItem(
      tween: Tween(
        begin: .86,
        end: 1.14,
      ).chain(CurveTween(curve: Curves.easeOut)),
      weight: 1,
    ),
    TweenSequenceItem(
      tween: Tween(
        begin: 1.14,
        end: 1.0,
      ).chain(CurveTween(curve: Curves.easeInOut)),
      weight: 1,
    ),
  ]);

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
      label: widget.name,
      selected: widget.chosen,
      builder: (context, hover, down) => Container(
        decoration: BoxDecoration(
          border: widget.first
              ? null
              : Border(left: BorderSide(color: tones.line)),
        ),
        alignment: Alignment.center,
        child: ScaleTransition(
          scale: _pop.drive(widget.back ? _settle : _bounce),
          child: InkFade(
            color: widget.chosen || hover ? tones.primary : tones.label,
            child: Glyph(widget.icon, size: widget.back ? 34 : 30),
          ),
        ),
      ),
    );
  }
}

class ToastBar extends StatefulWidget {
  const ToastBar({super.key, required this.over});

  final bool over;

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
      if (!widget.over) {
        return null;
      }
      return Toast(
        id: 'core.failed',
        text: () => app.failure,
        tone: ToastTone.warn,
        action: () =>
            app.text('settings.overlay.desktop.recovery.action.retry'),
        onAction: app.start,
      );
    }
    return app.toasts.over == widget.over ? app.toasts.current : null;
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
              padding: const EdgeInsets.fromLTRB(28, 0, 16, 20),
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
                            margin: 26,
                            tone: toast.tone == ToastTone.hot
                                ? KeyTone.go
                                : KeyTone.normal,
                            onTap: () => app.toasts.act(toast),
                          ),
                        ),
                      ),
                    ],
                    const SizedBox(width: 12),
                    if (toast.id == 'core.failed')
                      Pressable(
                        onTap: () => app.openFolder(app.logFolder),
                        label: app.text('core.logs'),
                        radius: 8,
                        builder: (context, hover, down) => Opacity(
                          opacity: hover ? .7 : 1,
                          child: const Padding(
                            padding: EdgeInsets.all(12),
                            child: DrawnIcon(Drawn.folder, size: 34),
                          ),
                        ),
                      )
                    else
                      Pressable(
                        onTap: app.toasts.dismiss,
                        focusable: false,
                        label: app.text('window.close'),
                        builder: (context, hover, down) => Opacity(
                          opacity: hover ? .7 : 1,
                          child: const Padding(
                            padding: EdgeInsets.all(12),
                            child: DrawnIcon(Drawn.cross, size: 28),
                          ),
                        ),
                      ),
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
