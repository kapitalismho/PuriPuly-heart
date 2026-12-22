import 'dart:math';

import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../app/nav.dart';
import '../app/stage.dart';
import '../core/protocol.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/marked_text.dart';
import '../ui/press.dart';
import '../ui/rise.dart';
import '../ui/slab.dart';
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
            box: quarters[switch (power) {
              Power.talk => 0,
              Power.listen => 1,
              Power.translation => 2,
              Power.captions => 3,
            }],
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
      listenable: Listenable.merge([app.core.dashboard, app.wanted]),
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
        return Slab(
          kind: tileKind(context, warn: state.warning && !on && !starting),
          on: on || starting,
          label: text,
          onTap: () => app.power(power, on: !(on || starting)),
          overlay: state.linked
              ? (context, hover) => _Lift(shown: hover)
              : null,
          child: TileFace(
            icon: starting ? const Ring() : Glyph(icon, size: 80),
            label: text,
          ),
        );
      },
    );
  }
}

class _Lift extends StatelessWidget {
  const _Lift({required this.shown});

  final bool shown;

  @override
  Widget build(BuildContext context) => Align(
    alignment: Alignment.bottomCenter,
    child: AnimatedOpacity(
      duration: Time.hover,
      opacity: shown ? 1 : 0,
      child: Pressable(
        focusable: false,
        onTap: () => context.app.nav.go(Place.link),
        label: context.app.text('settings.subtab.sharing'),
        builder: (context, hover, down) {
          final ink = Ink.of(context);
          return Container(
            height: 72,
            alignment: Alignment.center,
            decoration: BoxDecoration(
              color: ink.withValues(alpha: hover ? .28 : .18),
              borderRadius: const BorderRadius.vertical(
                bottom: Radius.circular(panelRadius),
              ),
            ),
            child: const DrawnIcon(Drawn.go, size: 36),
          );
        },
      ),
    ),
  );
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

class _DisplayState extends State<Display> {
  static const _hints = [
    'display.input_hint',
    'display.input_hint_tip.cloud_stt',
    'display.input_hint_tip.tab_swap',
    'display.input_hint_tip.earmuffs',
    'display.input_hint_tip.puri_help',
  ];
  static final _random = _hints[Random().nextInt(_hints.length)];
  static const _yielding = {'overlay_fallback', 'overlay_failure'};

  String? _turn;
  double _cap = 48;

  _Shown _content(AppModel app, {Notice? notice}) {
    final text = app.text;
    final echo = app.echo.value;
    final live = app.core.live.value;
    final turn = switch (live?.latest) {
      LiveStateLatest.self => live!.self,
      LiveStateLatest.peer => live!.peer,
      null => null,
    };
    if (notice != null &&
        !((notice.working || _yielding.contains(notice.id)) &&
            (echo != null || turn != null))) {
      return (
        id: 'notice:${notice.id}:${notice.message.id}',
        text: text.message(notice.message),
        language: null,
        translated: false,
        source: false,
      );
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
    final state = app.core.dashboard.value;
    final warning = switch (state) {
      null => null,
      _ when state.talk.state == CaptureTileState.warning => state.talk.message,
      _ when state.listen.state == CaptureTileState.warning =>
        state.listen.message,
      _ when state.translation.state == TileState.warning =>
        state.translation.message,
      _ when state.captions.state == TileState.warning =>
        state.captions.message,
      _ => null,
    };
    final status = switch (state) {
      _ when warning != null => text.message(warning),
      null => text('core.starting'),
      _
          when state.talk.state == CaptureTileState.starting ||
              state.listen.state == CaptureTileState.starting =>
        text('display.connecting'),
      _ when state.talk.on || state.listen.on => text('display.connected'),
      _ => text('display.disconnected'),
    };
    return (
      id: 'status:$status',
      text: status,
      language: null,
      translated: false,
      source: false,
    );
  }

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    final tones = Tones.of(context);
    return Stack(
      children: [
        Positioned(
          left: 40,
          right: 40,
          top: 30,
          height: 204,
          child: ListenableBuilder(
            listenable: Listenable.merge([
              app.core.dashboard,
              app.core.notices,
              app.core.live,
              app.echo,
            ]),
            builder: (context, _) {
              final notice = app.core.notices.value.firstOrNull;
              final shown = _content(app, notice: notice);
              if (shown.id != _turn) {
                _turn = shown.id;
                _cap = 48;
              }
              final action = shown.id.startsWith('notice:')
                  ? notice?.action
                  : null;
              final body = MarkedText(
                shown.text,
                key: ValueKey('${shown.id}:${shown.translated}'),
                size: 48,
                cap: shown.translated ? _cap : null,
                height: 1.36,
                language: shown.language,
                marked: shown.translated,
                color: shown.source ? tones.label : tones.on,
                onSized: (size) => shown.source ? _cap = size : null,
              );
              return Rise(
                key: ValueKey('${shown.id}:${shown.translated}'),
                child: action?.label == null
                    ? Align(
                        alignment: Alignment.topLeft,
                        child: PickableText(
                          onPicked: app.pick,
                          child: body,
                        ),
                      )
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
                        ],
                      ),
              );
            },
          ),
        ),
        Positioned(
          left: 24,
          right: 24,
          bottom: 24,
          child: Well(
            height: 66,
            child: Entry(
              controller: app.dashText,
              focusNode: app.entryFocus,
              hint: app.text(
                app.core.launch.value?.firstRun ?? false
                    ? _hints.first
                    : _random,
              ),
              hintSize: 24,
              onChanged: app.typing,
              onSubmitted: app.submit,
            ),
          ),
        ),
      ],
    );
  }
}
