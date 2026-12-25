import 'dart:async';
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter/widgets.dart';

import '../app/links.dart';
import '../app/model.dart';
import '../app/passage.dart';
import '../app/stage.dart';
import '../core/paths.dart';
import '../ui/fit_text.dart';
import '../ui/fonts.dart';
import '../ui/kit.dart';
import '../ui/press.dart';
import '../ui/rise.dart';
import '../ui/tokens.dart';

typedef Friend = ({
  String name,
  String picture,
  String? url,
  double x,
  double y,
  double size,
  double tilt,
});

const _crew = <Friend>[
  (
    name: 'salee',
    picture: 'salee_pic',
    url: contactUrl,
    x: 889,
    y: 110,
    size: 178,
    tilt: -6,
  ),
  (
    name: 'SUI_32C',
    picture: 'special_thanks/sui_32c',
    url: 'https://x.com/SUI32C',
    x: 774,
    y: 250,
    size: 178,
    tilt: 8,
  ),
  (
    name: 'FLUVIA',
    picture: 'special_thanks/fluvia',
    url:
        'https://vrchat.com/home/user/usr_250dc79b-edbe-4d1d-be71-c7f2cd207ea6',
    x: 648,
    y: 379,
    size: 168,
    tilt: -9,
  ),
  (
    name: '梅雨Shiro',
    picture: 'special_thanks/tsuyu_shiro',
    url: 'https://www.instagram.com/moena1213?fqnt=MWNnMnJzemRsZ3o2MQ%3D%3D',
    x: 891,
    y: 583,
    size: 160,
    tilt: 6,
  ),
  (
    name: 'xxxxxShiro',
    picture: 'special_thanks/xxxxxshiro',
    url:
        'https://vrchat.com/home/user/usr_39788233-af01-47a4-92da-c5ee39b20e06',
    x: 302,
    y: 93,
    size: 154,
    tilt: -11,
  ),
  (
    name: 'KOZ39',
    picture: 'special_thanks/koz39',
    url: 'https://github.com/KOZ39',
    x: 1043,
    y: 581,
    size: 148,
    tilt: 9,
  ),
  (
    name: 'Nagikokoro',
    picture: 'special_thanks/nagikokoro',
    url: 'https://www.nagikokoro.best/',
    x: 822,
    y: 452,
    size: 142,
    tilt: -5,
  ),
  (
    name: 'Ephedrine',
    picture: 'special_thanks/ephedrine',
    url: 'https://x.com/NUN1EL',
    x: 448,
    y: 357,
    size: 138,
    tilt: 10,
  ),
  (
    name: 'EA_PE',
    picture: 'special_thanks/ea_pe',
    url: 'https://discord.com/users/859837257917136918',
    x: 218,
    y: 319,
    size: 134,
    tilt: -7,
  ),
  (
    name: 'Han โชเล่ย์',
    picture: 'special_thanks/han_chole',
    url: null,
    x: 577,
    y: 617,
    size: 130,
    tilt: 12,
  ),
  (
    name: '_Ykol魚',
    picture: 'special_thanks/ykol',
    url: null,
    x: 243,
    y: 617,
    size: 126,
    tilt: -8,
  ),
  (
    name: 'nunu299',
    picture: 'special_thanks/nunu299',
    url: 'https://x.com/nunu2991',
    x: 956,
    y: 334,
    size: 122,
    tilt: 5,
  ),
  (
    name: 'kascr_',
    picture: 'special_thanks/kascr',
    url: 'https://github.com/kascr',
    x: 1050,
    y: 141,
    size: 118,
    tilt: 10,
  ),
  (
    name: 'Welcius',
    picture: 'special_thanks/welcius',
    url:
        'https://vrchat.com/home/user/usr_7d77c22e-bc62-472f-acf3-33a3ab71ec57',
    x: 327,
    y: 383,
    size: 114,
    tilt: -6,
  ),
  (
    name: 'Cornerfish',
    picture: 'special_thanks/cornerfish',
    url: 'https://space.bilibili.com/15157346',
    x: 468,
    y: 71,
    size: 110,
    tilt: 7,
  ),
  (
    name: 'fzcfweasdferttgg-png',
    picture: 'special_thanks/fzcfweasdferttgg_png',
    url: 'https://github.com/fzcfweasdferttgg-png',
    x: 69,
    y: 323,
    size: 108,
    tilt: -12,
  ),
  (
    name: 'motoka96',
    picture: 'special_thanks/motoka96',
    url: null,
    x: 748,
    y: 608,
    size: 104,
    tilt: 8,
  ),
  (
    name: 'Just Monika V',
    picture: 'special_thanks/just_monika_v',
    url: null,
    x: 600,
    y: 187,
    size: 102,
    tilt: -4,
  ),
  (
    name: 'morgan9e',
    picture: 'special_thanks/morgan9e',
    url: 'https://github.com/morgan9e',
    x: 457,
    y: 625,
    size: 100,
    tilt: 11,
  ),
  (
    name: '~ eri ~',
    picture: 'special_thanks/eri',
    url: 'https://x.com/39eri_vr',
    x: 129,
    y: 628,
    size: 98,
    tilt: -9,
  ),
];

class BigWord extends StatelessWidget {
  const BigWord(this.text, {super.key, this.size = 372, this.color});

  final String text;
  final double size;
  final Color? color;

  @override
  Widget build(BuildContext context) => Transform.translate(
    offset: Offset(size * .0175, 0),
    child: Text(
      text,
      softWrap: false,
      style: bigWordStyle(size)
          .copyWith(color: color ?? Tones.of(context).onActive),
    ),
  );
}

TextStyle bigWordStyle(double size) => TextStyle(
  inherit: false,
  fontFamily: nanum,
  fontWeight: FontWeight.w700,
  fontSize: size,
  height: .84,
  letterSpacing: size * -.035,
  leadingDistribution: TextLeadingDistribution.even,
  textBaseline: TextBaseline.alphabetic,
);

class AboutScreen extends StatefulWidget {
  const AboutScreen({super.key});

  @override
  State<AboutScreen> createState() => _AboutScreenState();
}

class _AboutScreenState extends State<AboutScreen>
    with SingleTickerProviderStateMixin {
  static final _span = 200 + (_crew.length - 1) * 62 + 560;

  late final _pop = AnimationController(
    vsync: this,
    duration: Duration(milliseconds: _span),
  )..forward();
  int? _top;
  int? _pointed;
  Timer? _leaving;

  @override
  void dispose() {
    _pop.dispose();
    _leaving?.cancel();
    super.dispose();
  }

  void _point(int index, bool over) {
    if (over) {
      _leaving?.cancel();
      setState(() => _top = _pointed = index);
    } else if (_pointed == index) {
      setState(() => _pointed = null);
      _leaving = Timer(
        const Duration(milliseconds: 160),
        () => setState(() => _top = null),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    final tones = Tones.of(context);
    final order = [
      for (var index = 0; index < _crew.length; index++)
        if (index != _top) index,
      ?_top,
    ];
    return Board(
      panels: [
        PanelSpec(
          id: 'about',
          box: const Rect.fromLTWH(-16, -64, designWidth, designHeight + 10),
          color: tones.active,
          radius: 0,
          still: true,
          child: Rise(
            by: 0,
            duration: Time.enter,
            child: Stack(
              children: [
                for (final (word, left, top, size, way, color) in [
                  ('Puri', 34.0, 39.0, 372.0, -1, tones.onActive),
                  ('Puly', 34.0, 351.5, 372.0, 1, tones.onActive),
                  ('<3', 770.0, 231.6, 290.0, 1, tones.soft),
                ])
                  Positioned(
                    left: left,
                    top: top,
                    child: _Passing(
                      at: (passage) => Matrix4.translationValues(
                        way * 14 * passage.sway * passage.shown.value,
                        0,
                        0,
                      ),
                      child: BigWord(word, size: size, color: color),
                    ),
                  ),
                Positioned(
                  right: 44,
                  bottom: barHeight + 36,
                  child: _Passing(
                    at: (passage) => Matrix4.translationValues(
                      0,
                      -760 * passage.part(60, 470, Curves.easeInOutCubic),
                      0,
                    ),
                    child: ValueListenableBuilder(
                      valueListenable: app.core.app,
                      builder: (context, state, _) => state == null
                          ? const SizedBox.shrink()
                          : WordButton(
                              onTap: () => app.open(repositoryUrl),
                              label: 'v${state.coreVersion}',
                              ink: tones.onActive,
                              hoverInk: tones.dark ? tones.primary : tones.soft,
                              builder: (context, hover, down) => FitText(
                                'v${state.coreVersion}',
                                size: 40,
                                height: 1.2,
                              ),
                            ),
                    ),
                  ),
                ),
                for (final index in order)
                  _Sticker(
                    key: ValueKey(index),
                    friend: _crew[index],
                    leans: index.isOdd ? 7 : -7,
                    delay: 200.0 + index * 7 % _crew.length * 62,
                    clock: _pop,
                    span: _span.toDouble(),
                    pointed: _pointed == index,
                    onPoint: (over) => _point(index, over),
                  ),
                if (_top case final top?)
                  _Tag(
                    key: const ValueKey('tag'),
                    friend: _crew[top],
                    shown: _pointed == top,
                  ),
              ],
            ),
          ),
        ),
      ],
    );
  }
}

class _Passing extends StatelessWidget {
  const _Passing({required this.at, required this.child});

  final Matrix4 Function(Passage passage) at;
  final Widget child;

  @override
  Widget build(BuildContext context) {
    final passage = Passage.of(context);
    return AnimatedBuilder(
      animation: passage.shown,
      child: child,
      builder: (context, child) => Transform(
        alignment: Alignment.center,
        transform: at(passage),
        child: child,
      ),
    );
  }
}

class _Sticker extends StatelessWidget {
  const _Sticker({
    super.key,
    required this.friend,
    required this.leans,
    required this.delay,
    required this.clock,
    required this.span,
    required this.pointed,
    required this.onPoint,
  });

  final Friend friend;
  final double leans;
  final double delay;
  final Animation<double> clock;
  final double span;
  final bool pointed;
  final ValueChanged<bool> onPoint;

  static const _snap = Cubic(.2, .7, .4, 1);
  static const _frames = [
    (0.0, 0.0, 0.0),
    (.34, 1.26, 1.16),
    (.56, .88, .95),
    (.76, 1.06, 1.03),
    (1.0, 1.0, 1.0),
  ];

  static Offset _scale(double at) {
    for (var index = 1; index < _frames.length; index++) {
      final (end, x, y) = _frames[index];
      if (at <= end) {
        final (start, fromX, fromY) = _frames[index - 1];
        final curve = switch (index) {
          1 => _snap,
          4 => Curves.linear,
          _ => Curves.easeInOut,
        };
        final t = curve.transform((at - start) / (end - start));
        return Offset(fromX + (x - fromX) * t, fromY + (y - fromY) * t);
      }
    }
    return const Offset(1, 1);
  }

  Matrix4 _pass(Passage passage) {
    final near = (friend.size - 98) / 80;
    final gone = passage.part(
      (1 - near) * 90,
      480 - near * 60,
      Curves.easeInOutCubic,
    );
    final lean = leans * passage.part(0, 480, Curve$.cubic);
    return Matrix4.translationValues(
      0,
      -(friend.y + friend.size + 40) * gone,
      0,
    )..rotateZ((friend.tilt + lean) * math.pi / 180);
  }

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    final url = friend.url;
    final size = friend.size;
    final die = Pressable(
      focusable: url != null,
      radius: size / 2,
      cursor: url == null ? MouseCursor.defer : null,
      label: friend.name,
      onTap: url == null ? null : () => app.open(url),
      builder: (context, hover, down) => AnimatedScale(
        duration: down && url != null
            ? const Duration(milliseconds: 80)
            : const Duration(milliseconds: 200),
        curve: Curve$.back,
        scale: down && url != null
            ? .92
            : pointed
            ? 1.1
            : 1,
        child: _Die(friend: friend, lifted: pointed),
      ),
    );
    return Positioned(
      left: friend.x - size / 2,
      top: friend.y - size / 2,
      width: size,
      height: size,
      child: _Passing(
        at: _pass,
        child: MouseRegion(
          onEnter: (_) => onPoint(true),
          onExit: (_) => onPoint(false),
          child: AnimatedBuilder(
            animation: clock,
            child: RepaintBoundary(child: die),
            builder: (context, child) {
              final now = clock.value * span - delay;
              if (now >= 560) {
                return child!;
              }
              if (now <= 0) {
                return Opacity(opacity: 0, child: child);
              }
              final scale = _scale(now / 560);
              final turn = now >= 420
                  ? 0.0
                  : -38 * (1 - Curve$.back.transform(now / 420));
              return Transform(
                alignment: Alignment.center,
                transform: Matrix4.rotationZ(turn * math.pi / 180)
                  ..scaleByDouble(scale.dx, scale.dy, 1, 1),
                child: child,
              );
            },
          ),
        ),
      ),
    );
  }
}

class _Die extends StatelessWidget {
  const _Die({required this.friend, required this.lifted});

  final Friend friend;
  final bool lifted;

  @override
  Widget build(BuildContext context) {
    final shade = Tones.of(context).shade;
    final pixels =
        friend.size *
        MediaQuery.sizeOf(context).width *
        MediaQuery.devicePixelRatioOf(context) /
        designWidth;
    return AnimatedContainer(
      duration: const Duration(milliseconds: 200),
      padding: const EdgeInsets.all(7),
      decoration: BoxDecoration(
        color: const Color(0xffffffff),
        shape: BoxShape.circle,
        boxShadow: lifted
            ? [
                BoxShadow(
                  color: shade.withValues(alpha: .2),
                  offset: const Offset(0, 2),
                  blurRadius: 3,
                ),
                BoxShadow(
                  color: shade.withValues(alpha: .36),
                  offset: const Offset(0, 18),
                  blurRadius: 30,
                  spreadRadius: -4,
                ),
              ]
            : [
                BoxShadow(
                  color: shade.withValues(alpha: .24),
                  offset: const Offset(0, 1),
                  blurRadius: 2,
                ),
                BoxShadow(
                  color: shade.withValues(alpha: .3),
                  offset: const Offset(0, 7),
                  blurRadius: 14,
                  spreadRadius: -3,
                ),
              ],
      ),
      child: ClipOval(
        child: Image(
          image: ResizeImage(
            FileImage(
              File('${sharedData.path}/pictures/${friend.picture}.png'),
            ),
            width: (pixels * 1.1).ceil(),
            policy: ResizeImagePolicy.fit,
          ),
          fit: BoxFit.cover,
          filterQuality: FilterQuality.medium,
          gaplessPlayback: true,
        ),
      ),
    );
  }
}

class _Tag extends StatelessWidget {
  const _Tag({super.key, required this.friend, required this.shown});

  final Friend friend;
  final bool shown;

  @override
  Widget build(BuildContext context) {
    final shade = Tones.of(context).shade;
    const height = 28 * 1.2 + 13;
    final half = friend.size / 2;
    final above = friend.y + half > 620;
    final angle = friend.tilt * math.pi / 180;
    final reach = (above ? -1 : 1) * (half - 12 + height / 2);
    final x = friend.x - math.sin(angle) * reach;
    final y = friend.y + math.cos(angle) * reach;
    return Positioned.fill(
      child: IgnorePointer(
        child: CustomSingleChildLayout(
          delegate: _TagPlace(Offset(x, y)),
          child: AnimatedOpacity(
            duration: const Duration(milliseconds: 140),
            opacity: shown ? 1 : 0,
            child: AnimatedScale(
              duration: const Duration(milliseconds: 200),
              curve: Curve$.back,
              scale: shown ? 1 : .7,
              child: Container(
                padding: const EdgeInsets.fromLTRB(20, 7, 20, 6),
                decoration: BoxDecoration(
                  color: const Color(0xffffffff),
                  borderRadius: BorderRadius.circular(22),
                  boxShadow: [
                    BoxShadow(
                      color: shade.withValues(alpha: .3),
                      offset: const Offset(0, 6),
                      blurRadius: 14,
                    ),
                  ],
                ),
                child: FitText(
                  friend.name,
                  size: 28,
                  height: 1.2,
                  color: const Color(0xff554847),
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _TagPlace extends SingleChildLayoutDelegate {
  const _TagPlace(this.at);

  final Offset at;

  @override
  BoxConstraints getConstraintsForChild(BoxConstraints constraints) =>
      constraints.loosen();

  @override
  Offset getPositionForChild(Size size, Size child) => Offset(
    (at.dx - child.width / 2).clamp(12, size.width - child.width - 12),
    at.dy - child.height / 2,
  );

  @override
  bool shouldRelayout(_TagPlace old) => old.at != at;
}
