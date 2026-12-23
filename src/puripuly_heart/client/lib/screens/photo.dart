import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../app/needs.dart';
import '../app/stage.dart';
import '../core/protocol.dart';
import '../covers/engine_cover.dart';
import '../covers/options_cover.dart';
import '../covers/server_cover.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/press.dart';
import '../ui/reverted.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'setting_card.dart';

class PhotoScreen extends StatefulWidget {
  const PhotoScreen({super.key});

  @override
  State<PhotoScreen> createState() => _PhotoScreenState();
}

class _PhotoScreenState extends State<PhotoScreen> {
  static const _heliumDaily = 20;

  late final AppModel _app = context.app;
  late String _counted = _source;
  bool? _on;
  int _swaps = 0;

  String get _source =>
      '${_app.core.settings.text('photo.route')}:'
      '${_app.core.settings.text('photo.gemini_fallback')}';

  @override
  void initState() {
    super.initState();
    _app.core.settings.addListener(_recount);
    _refresh();
  }

  @override
  void dispose() {
    _app.core.settings.removeListener(_recount);
    super.dispose();
  }

  void _recount() {
    if (_app.core.settings.changing || _counted == _source) {
      return;
    }
    _counted = _source;
    _refresh();
  }

  void _signedIn() {
    _app.nav.setFold(null);
    _refresh();
  }

  void _refresh() => unawaited(_app.core.run(const PhotoRefreshCommand()));

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    return ListenableBuilder(
      listenable: Listenable.merge([app.live, app.nav, app.core.photo]),
      builder: (context, _) {
        final on = app.core.settings.flag('photo.enabled');
        if (_on != null && _on != on) {
          _swaps++;
        }
        _on = on;
        final stage = on
            ? _stage(context, app)
            : Center(
                child: Enter(
                  kind: EnterKind.item,
                  child: FitText(
                    'Zzz...',
                    size: 72,
                    color: Tones.of(context).label,
                  ),
                ),
              );
        return Board(
          panels: [
            PanelSpec(
              id: 'photo',
              box: const Rect.fromLTWH(0, 0, 240, 673),
              child: Reverted(
                fields: const {'photo.enabled'},
                child: Slab(
                  kind: tileKind(context),
                  on: on,
                  label: 'PHOTO',
                  toggle: true,
                  onTap: () {
                    app.nav.setFold(null);
                    app.change({'photo.enabled': !on});
                  },
                  child: const TileFace(
                    icon: Glyph(Icons$.photo, size: 80),
                    label: 'PHOTO',
                  ),
                ),
              ),
            ),
            PanelSpec(
              id: 'stage',
              box: const Rect.fromLTWH(256, 0, 848, 689),
              color: Tones.of(context).surface,
              child: _swaps == 0
                  ? stage
                  : EnterScope(
                      key: ValueKey(_swaps),
                      fromPress: false,
                      child: stage,
                    ),
            ),
          ],
        );
      },
    );
  }

  Widget _stage(BuildContext context, AppModel app) {
    final text = app.text;
    final tones = Tones.of(context);
    final settings = app.core.settings;
    final photo = app.core.photo.value;
    final route = settings.text('photo.route');
    final managed = route == 'managed';
    final gemini = route == 'gemini';
    final left = gemini ? photo?.heliumRemaining : photo?.remaining;
    final all = gemini ? _heliumDaily : photo?.allowance;
    final fold = app.nav.fold;
    return Stack(
      children: [
        CardTitle(
          text(
            managed || gemini
                ? 'settings.photo.remaining.title'
                : 'settings.photo.enabled.title',
          ),
          right: 400,
        ),
        if (managed || gemini)
          Positioned(
            left: 44,
            top: 78,
            child: _Count(
              left: left,
              share: left == null || all == null || all == 0
                  ? 0
                  : (left / all).clamp(0, 1),
            ),
          ),
        if (managed)
          Positioned(
            left: 32,
            top: 300,
            width: 440,
            child: Enter(
              kind: EnterKind.item,
              child: FitText(
                text('settings.photo.remaining.promotion'),
                size: 26,
                color: tones.primary,
              ),
            ),
          ),
        const Positioned(right: 50, top: 46, child: _Sample()),
        Positioned(
          left: 32,
          right: 32,
          bottom: 32,
          child: FoldKeys(
            open: fold != null,
            keys: switch (fold) {
              'model' => optionKeys(context, 'photo.selection'),
              'route' => optionKeys(context, 'photo.route'),
              'fallback' => optionKeys(context, 'photo.gemini_fallback'),
              _ => [
                Reverted(
                  fields: const {'photo.selection'},
                  child: KeyCap(
                    _chosen(app, 'photo.selection'),
                    size: KeySize.value,
                    onTap: () => app.nav.setFold('model'),
                  ),
                ),
                gemini ? _fallback(app) : _route(app),
                const ToggleKey(
                  'photo.delete_translated',
                  'settings.photo.delete_translated.title',
                  height: 68,
                  textSize: 28,
                ),
              ],
            },
          ),
        ),
      ],
    );
  }

  String _chosen(AppModel app, String field) {
    final option = app.core.chosen(field);
    return option == null ? '' : app.text.option(option);
  }

  Widget _route(AppModel app) {
    final custom = app.core.settings['photo.selection'] == 'custom';
    final many = (app.core.rule('photo.route')?.options?.length ?? 0) > 1;
    final route = app.core.chosen('photo.route');
    final missing = route != null && lacksKey(route);
    return Reverted(
      fields: const {'photo.route'},
      child: KeyCap(
        _chosen(app, 'photo.route'),
        height: 68,
        textSize: 28,
        tone: missing
            ? KeyTone.warn
            : many || custom
            ? KeyTone.normal
            : KeyTone.still,
        onTap: custom
            ? () => app.nav.open(ServerCover(Server.photo))
            : () {
                app.nav.setFold('route');
                if (missing) {
                  openNeed(app, route.needs!, then: _signedIn);
                }
              },
      ),
    );
  }

  Widget _fallback(AppModel app) {
    final route = app.core.chosen('photo.route');
    final ready = route == null || route.available;
    return Row(
      children: [
        Expanded(
          child: Reverted(
            fields: const {'photo.route'},
            child: KeyCap(
              _chosen(app, 'photo.route'),
              height: 68,
              textSize: 28,
              tone: ready ? KeyTone.still : KeyTone.warn,
              onTap: () => pickOption(app, 'photo.route', route!),
            ),
          ),
        ),
        const SizedBox(width: 16),
        Expanded(
          child: Reverted(
            fields: const {'photo.gemini_fallback'},
            child: KeyCap(
              '${app.text('settings.photo.gemini_fallback.title')}  '
              '${_chosen(app, 'photo.gemini_fallback')}',
              height: 68,
              textSize: 28,
              onTap: () => app.nav.setFold('fallback'),
            ),
          ),
        ),
      ],
    );
  }
}

class _Count extends StatelessWidget {
  const _Count({required this.left, required this.share});

  final int? left;
  final double share;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    return Enter(
      kind: EnterKind.item,
      child: SizedBox(
        width: 460,
        height: 209,
        child: Stack(
          clipBehavior: Clip.none,
          children: [
            Positioned(
              left: -14,
              bottom: 209 * .12,
              width: 420,
              height: 209 * .4,
              child: DecoratedBox(
                decoration: BoxDecoration(
                  color: tones.pale,
                  borderRadius: BorderRadius.circular(10),
                ),
              ),
            ),
            AnimatedPositioned(
              duration: Time.move,
              curve: Curve$.cubic,
              left: -14,
              bottom: 209 * .12,
              width: 420 * share,
              height: 209 * .4,
              child: DecoratedBox(
                decoration: BoxDecoration(
                  color: tones.stroke,
                  borderRadius: BorderRadius.circular(10),
                ),
              ),
            ),
            FitText(left == null ? '–' : '$left', size: 190, height: 1.1),
          ],
        ),
      ),
    );
  }
}

class _Sample extends StatefulWidget {
  const _Sample();

  @override
  State<_Sample> createState() => _SampleState();
}

class _SampleState extends State<_Sample> {
  bool _original = false;

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    final tones = Tones.of(context);
    return Pressable(
      focusable: false,
      onTap: () => setState(() => _original = !_original),
      builder: (context, hover, down) => AnimatedRotation(
        duration: Time.move,
        curve: Curve$.back,
        turns: hover ? 0 : 4 / 360,
        child: AnimatedScale(
          duration: Time.move,
          curve: Curve$.back,
          scale: hover ? 1.03 : 1,
          child: Container(
            width: 316,
            height: 270,
            padding: const EdgeInsets.fromLTRB(14, 14, 14, 44),
            decoration: BoxDecoration(
              color: tones.panel,
              borderRadius: BorderRadius.circular(14),
              boxShadow: [
                BoxShadow(color: tones.edge, offset: const Offset(0, 10)),
              ],
            ),
            child: Stack(
              clipBehavior: Clip.none,
              children: [
                ClipRRect(
                  borderRadius: BorderRadius.circular(8),
                  child: CustomPaint(
                    size: const Size(288, 212),
                    painter: ShopPainter(tones),
                  ),
                ),
                Positioned(
                  left: 0,
                  right: 0,
                  top: 48,
                  child: Center(
                    child: Container(
                      padding: const EdgeInsets.symmetric(
                        horizontal: 18,
                        vertical: 8,
                      ),
                      constraints: const BoxConstraints(maxWidth: 256),
                      decoration: BoxDecoration(
                        color: tones.panel,
                        borderRadius: BorderRadius.circular(8),
                      ),
                      child: Ink(
                        color: tones.on,
                        child: _original
                            ? FitText(
                                app.text.locale == 'ja' ? '어서 오세요' : 'いらっしゃいませ',
                                size: 27,
                              )
                            : Mark(
                                key: const ValueKey('translated'),
                                child: FitText(
                                  app.text('settings.photo.sample_sign'),
                                  size: 27,
                                ),
                              ),
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}

class ShopPainter extends CustomPainter {
  const ShopPainter(this.tones);

  final Tones tones;

  static final _awning = svgPath(
    'M34 74H254V96Q240 112 226 96Q212 112 198 96Q184 112 170 96Q157 112 144 96'
    'Q130 112 116 96Q102 112 88 96Q75 112 62 96Q48 112 34 96Z',
  );

  @override
  void paint(Canvas canvas, Size size) {
    final paint = Paint();
    void box(double x, double y, double w, double h, double r) =>
        canvas.drawRRect(
          RRect.fromLTRBR(x, y, x + w, y + h, Radius.circular(r)),
          paint,
        );
    paint.color = tones.tonal;
    canvas.drawRect(Offset.zero & size, paint);
    paint.color = tones.skin;
    box(34, 20, 220, 200, 10);
    paint.color = tones.primary.withValues(alpha: .75);
    canvas.drawPath(_awning, paint);
    paint.color = tones.panel.withValues(alpha: .8);
    box(62, 130, 64, 90, 6);
    box(150, 130, 78, 46, 6);
  }

  @override
  bool shouldRepaint(ShopPainter old) => old.tones != tones;
}
