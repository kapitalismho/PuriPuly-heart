import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../app/nav.dart';
import '../app/stage.dart';
import '../core/link.dart';
import '../core/protocol.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/press.dart';
import '../ui/rise.dart';
import '../ui/slab.dart';
import '../ui/spoken_text.dart';
import '../ui/tokens.dart';
import 'deck.dart';

const quarters = [
  Rect.fromLTWH(0, 0, 240, 323),
  Rect.fromLTWH(252, 0, 240, 323),
  Rect.fromLTWH(0, 351, 240, 323),
  Rect.fromLTWH(252, 351, 240, 323),
];

class DashboardScreen extends StatelessWidget {
  const DashboardScreen({super.key});

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    return Board(
      panels: [
        for (final (index, power) in Power.values.indexed)
          PanelSpec(
            id: power.name,
            box: switch (power) {
              Power.talk => quarters[0],
              Power.listen => _LinkBehind.box,
              Power.translation => quarters[2],
              Power.captions => quarters[3],
            },
            child: PowerTile(Power.values[index]),
          ),
        PanelSpec(
          id: 'display',
          box: const Rect.fromLTWH(503, 0, 601, 339),
          color: tones.surface,
          child: const Display(),
        ),
        const PanelSpec(
          id: 'deck',
          box: Rect.fromLTWH(503, 351, 601, 351),
          child: Deck(),
        ),
      ],
    );
  }
}

typedef PowerLook = ({bool on, bool starting, bool warning, bool linked});

class PowerTile extends StatelessWidget {
  const PowerTile(this.power, {super.key});

  final Power power;

  static PowerLook look(DashboardState? state, Power power) => switch (power) {
    Power.talk => _capture(state?.talk, linked: false),
    Power.listen => _capture(
      state?.listen,
      linked: state?.directLinkActive ?? false,
    ),
    Power.translation => _plain(state?.translation),
    Power.captions => _plain(state?.captions),
  };

  static PowerLook _capture(CaptureTile? tile, {required bool linked}) => (
    on: tile?.on ?? false,
    starting: tile?.state == CaptureTileState.starting,
    warning: tile?.state == CaptureTileState.warning,
    linked: linked,
  );

  static PowerLook _plain(Tile? tile) => (
    on: tile?.on ?? false,
    starting: tile?.state == TileState.starting,
    warning: tile?.state == TileState.warning,
    linked: false,
  );

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    return ListenableBuilder(
      listenable: Listenable.merge([
        app.core.dashboard,
        app.core.catalog,
        app.wanted,
      ]),
      builder: (context, _) {
        final state = look(app.core.dashboard.value, power);
        final wanted = app.wanted.value[power];
        final on = wanted ?? state.on;
        final starting = wanted == true || (wanted == null && state.starting);
        final (label, icon) = switch (power) {
          Power.talk => ('stt', Icons$.mic),
          Power.listen when state.linked => ('link', Icons$.link),
          Power.listen => ('peer', Icons$.headset),
          Power.translation => ('trans', Icons$.translate),
          Power.captions => ('overlay', Icons$.captions),
        };
        final text = label == 'link'
            ? app.text('dashboard.link_label')
            : app.text('dashboard.${label}_label');
        final warn = state.warning && !starting;
        final tile = _WarnShake(
          warn: warn,
          child: Slab(
            kind: tileKind(context, warn: warn),
            on: on || starting,
            toggle: true,
            label: text,
            onTap: () => app.power(power, on: !(on || starting)),
            child: TileFace(
              icon: _PowerIcon(icon, starting: starting),
              label: text,
            ),
          ),
        );
        return power == Power.listen
            ? _LinkBehind(linked: state.linked, child: tile)
            : tile;
      },
    );
  }
}

class _PowerIcon extends StatefulWidget {
  const _PowerIcon(this.icon, {required this.starting});

  final IconData icon;
  final bool starting;

  @override
  State<_PowerIcon> createState() => _PowerIconState();
}

class _PowerIconState extends State<_PowerIcon> {
  static const _patience = Duration(milliseconds: 800);
  static final _settle = Tween(
    begin: .84,
    end: 1.0,
  ).chain(CurveTween(curve: Curve$.back));
  static final _fade = CurveTween(curve: const Interval(.5, 1));

  Timer? _wait;
  bool _slow = false;

  @override
  void initState() {
    super.initState();
    _watch();
  }

  @override
  void didUpdateWidget(_PowerIcon old) {
    super.didUpdateWidget(old);
    if (old.starting != widget.starting) {
      _watch();
    }
  }

  void _watch() {
    _wait?.cancel();
    _slow = false;
    if (widget.starting) {
      _wait = Timer(_patience, () => setState(() => _slow = true));
    }
  }

  @override
  void dispose() {
    _wait?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => AnimatedSwitcher(
    duration: Time.turn,
    transitionBuilder: (child, shown) => FadeTransition(
      opacity: shown.drive(_fade),
      child: ScaleTransition(scale: shown.drive(_settle), child: child),
    ),
    child: _slow
        ? const Ring(key: ValueKey('ring'))
        : Glyph(widget.icon, key: const ValueKey('icon'), size: 80),
  );
}

class _WarnShake extends StatefulWidget {
  const _WarnShake({required this.warn, required this.child});

  final bool warn;
  final Widget child;

  @override
  State<_WarnShake> createState() => _WarnShakeState();
}

class _WarnShakeState extends State<_WarnShake> {
  final _signal = ValueNotifier(0);

  @override
  void didUpdateWidget(_WarnShake old) {
    super.didUpdateWidget(old);
    if (widget.warn && !old.warn) {
      _signal.value++;
    }
  }

  @override
  void dispose() {
    _signal.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) =>
      ShakeOn(signal: _signal, by: 6, child: widget.child);
}

class _LinkBehind extends StatefulWidget {
  const _LinkBehind({required this.linked, required this.child});

  static const box = Rect.fromLTWH(252, 0, 240, 339);

  final bool linked;
  final Widget child;

  @override
  State<_LinkBehind> createState() => _LinkBehindState();
}

class _LinkBehindState extends State<_LinkBehind> {
  static const _peek = 72.0;
  static const _tuck = 32.0;
  static const _foot = 16.0;

  bool _hover = false;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    final shown = widget.linked && _hover;
    return MouseRegion(
      onEnter: (_) => setState(() => _hover = true),
      onExit: (_) => setState(() => _hover = false),
      child: Stack(
        clipBehavior: Clip.none,
        children: [
          if (widget.linked)
            Positioned(
              left: 12,
              right: 12,
              bottom: 0,
              height: _peek + _tuck,
              child: AnimatedOpacity(
                duration: Time.hover,
                curve: Curve$.out,
                opacity: shown ? 1 : 0,
                child: Pressable(
                  onTap: () => context.app.nav.go(Place.link),
                  radius: panelRadius,
                  face: tones.container,
                  label: context.app.text('settings.subtab.sharing'),
                  builder: (context, hover, down) => Container(
                    padding: const EdgeInsets.only(top: _tuck),
                    alignment: Alignment.center,
                    decoration: BoxDecoration(
                      color: hover ? tones.skin : tones.container,
                      borderRadius: BorderRadius.circular(panelRadius),
                    ),
                    child: DrawnIcon(
                      Drawn.go,
                      size: 34,
                      color: tones.onContainer,
                    ),
                  ),
                ),
              ),
            ),
          AnimatedPositioned(
            duration: Time.hover,
            curve: Curve$.out,
            left: 0,
            right: 0,
            top: 0,
            bottom: _foot + (shown ? _peek : 0),
            child: widget.child,
          ),
        ],
      ),
    );
  }
}

typedef _Shown = ({
  String id,
  String text,
  String? language,
  bool translated,
  bool source,
});

class Display extends StatefulWidget {
  const Display({super.key});

  @override
  State<Display> createState() => _DisplayState();
}

class _DisplayState extends State<Display> with SingleTickerProviderStateMixin {
  late final _mark = AnimationController(
    vsync: this,
    duration: Time.move,
    reverseDuration: Time.turn,
  );
  String? _turn;
  String? _echo;
  double _cap = 48;
  Key? _key;
  String? _spoken;
  String? _warned;
  Message? _trouble;
  bool _urgent = false;

  @override
  void dispose() {
    _mark.dispose();
    super.dispose();
  }

  void _weigh(String? warning, String? spoken, Message? trouble) {
    if (trouble != null && trouble != _trouble) {
      _urgent = false;
    } else if (warning != _warned) {
      _urgent = warning != null;
    } else if (spoken != _spoken) {
      _urgent = false;
    }
    _warned = warning;
    _spoken = spoken;
    _trouble = trouble;
  }

  _Shown _content(AppModel app, {Notice? notice}) {
    final text = app.text;
    final echo = app.echo.value;
    final trouble = app.trouble.value;
    final live = app.core.live.value;
    final turn = live?.turn;
    final state = app.core.dashboard.value;
    final pressing = state == null ? null : _pressing(state);
    _weigh(
      pressing == null ? null : text.message(pressing),
      echo ?? (turn == null ? null : '${live!.latest!.value}:${turn.id}'),
      trouble,
    );
    final urgent =
        _urgent &&
        !(notice != null &&
            notice.working &&
            pressing?.id == 'availability.asset_missing');
    if (notice != null &&
        !((notice.working || notice.id == 'overlay_failure') &&
            (echo != null || turn != null || trouble != null || urgent))) {
      return (
        id: 'notice:${notice.id}:${notice.message.id}',
        text: text.message(notice.message),
        language: null,
        translated: false,
        source: false,
      );
    }
    if (urgent) {
      return _status(text.message(pressing!));
    }
    if (trouble != null) {
      return _status(text.message(trouble));
    }
    if (echo != null) {
      return (
        id: 'echo',
        text: echo,
        language: app.core.settings.text('languages.source'),
        translated: false,
        source: true,
      );
    }
    if (turn != null) {
      final translation = turn.translations.firstOrNull;
      final shown = translation ?? turn.source;
      if (shown != null) {
        return (
          id: 'turn:${live!.latest!.value}:${turn.id}',
          text: shown.text,
          language: shown.language,
          translated: translation != null,
          source: translation == null,
        );
      }
    }
    return _status(switch (state) {
      null => text(
        app.core.phase.value == LinkPhase.failed
            ? 'display.disconnected'
            : 'core.starting',
      ),
      _ when pressing != null => text.message(pressing),
      _
          when state.talk.state == CaptureTileState.warning &&
              state.talk.message != null =>
        text.message(state.talk.message!),
      _ when state.talk.code == 'stopping' => text('display.stopping'),
      _ when state.talk.state == CaptureTileState.starting => text(
        'display.connecting',
      ),
      _ when state.talk.on => text('display.connected'),
      _ => text('display.disconnected'),
    });
  }

  static _Shown _status(String text) => (
    id: 'status:$text',
    text: text,
    language: null,
    translated: false,
    source: false,
  );

  static Message? _pressing(DashboardState state) => [
    if (state.talk.state == CaptureTileState.warning) state.talk.message,
    if (state.listen.state == CaptureTileState.warning) state.listen.message,
    if (state.translation.state == TileState.warning) state.translation.message,
  ].nonNulls.where((message) => message.id != 'display.failed').firstOrNull;

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    final tones = Tones.of(context);
    return MouseRegion(
      onEnter: (_) => _mark.animateTo(1, curve: Curve$.cubic),
      onExit: (_) => _mark.animateBack(0, curve: Curve$.cubic),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(40, 32, 32, 32),
        child: ListenableBuilder(
          listenable: Listenable.merge([
            app.core.dashboard,
            app.core.phase,
            app.core.notices,
            app.core.live,
            app.core.catalog,
            app.echo,
            app.trouble,
          ]),
          builder: (context, _) {
            final notice = app.core.notices.value.firstOrNull;
            final shown = _content(app, notice: notice);
            if (shown.id != _turn) {
              final landed =
                  _echo != null && shown.source && shown.text == _echo;
              _turn = shown.id;
              _echo = shown.id == 'echo' ? shown.text : null;
              if (!landed) {
                _cap = 48;
                _key = UniqueKey();
              }
            }
            final key = shown.translated
                ? ValueKey('${shown.id}:translated')
                : _key!;
            final action = shown.id.startsWith('notice:')
                ? notice?.action
                : null;
            final body = SpokenText(
              shown.text,
              size: 48,
              cap: shown.translated ? _cap : null,
              height: 1.43,
              language: shown.language,
              color: shown.source ? tones.label : tones.on,
              onSized: (size) => shown.source ? _cap = size : null,
              mark: _mark,
            );
            return Rise(
              key: key,
              by: 7,
              duration: const Duration(milliseconds: 260),
              curve: Curve$.cubic,
              child: action?.label == null
                  ? Align(alignment: Alignment.topLeft, child: body)
                  : Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Flexible(child: body),
                        const SizedBox(height: 16),
                        SizedBox(
                          width: 260,
                          child: KeyCap(
                            app.text.message(action!.label!),
                            size: KeySize.sub,
                            onTap: () => app.actOn(action.id),
                          ),
                        ),
                        const SizedBox(height: 4),
                      ],
                    ),
            );
          },
        ),
      ),
    );
  }
}
