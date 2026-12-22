import 'dart:math' as math;
import 'dart:ui' as ui;

import 'package:flutter/widgets.dart';

import '../core/catalog.dart';
import '../screens/about.dart';
import '../screens/deck.dart';
import '../screens/photo.dart';
import '../ui/icons.dart';
import '../ui/tokens.dart';
import 'lettering.dart';
import 'question.dart';
import 'timeline.dart';

enum Scene {
  talk(
    Icons$.mic,
    'dashboard.stt_label',
    tile: Rect.fromLTWH(16, 64, 240, 323),
  ),
  trans(
    Icons$.translate,
    'dashboard.trans_label',
    tile: Rect.fromLTWH(16, 415, 240, 323),
  ),
  listen(
    Icons$.headset,
    'dashboard.peer_label',
    tile: Rect.fromLTWH(268, 64, 240, 323),
  ),
  captions(
    Icons$.captions,
    'dashboard.overlay_label',
    tile: Rect.fromLTWH(268, 415, 240, 323),
  ),
  photo(Icons$.photo, null, title: 'PHOTO', tab: 2),
  voice(Icons$.hubVoice, null, title: 'VOICE', tab: 2),
  link(Icons$.link, 'dashboard.link_label', tab: 2),
  puri(null, null, title: 'Puri', tab: 1);

  const Scene(
    this.icon,
    this._label, {
    this.title = '',
    this.tile = Rect.zero,
    this.tab = -1,
  });

  final IconData? icon;
  final String? _label;
  final String title;
  final Rect tile;
  final int tab;

  bool get docks => tab < 0;

  String label(Catalog text) => _label == null ? title : text(_label);
}

final class Ending {
  Ending({required this.code, required this.key});

  final String code;
  final int key;
  ui.Image? dashboard;
  double scale = 1;

  void forget() {
    dashboard?.dispose();
    dashboard = null;
  }
}

abstract final class _Rose {
  static const field = Color(0xff373243);
  static const head = Color(0xffd5b0be);
  static const ink = Color(0xfff2eef7);
  static const caption = Color(0xffffa9ba);
}

const _full = Rect.fromLTWH(0, 0, designWidth, designHeight);
const _room = Rect.fromLTWH(519, 64, 601, 339);
const _deck = Rect.fromLTWH(519, 415, 601, 338);
const _tabs = [Icons$.dashboard, Icons$.chat, Icons$.settings, Icons$.about];
const _docked = [Scene.captions, Scene.trans, Scene.listen, Scene.talk];

final class Film extends Timeline {
  Film({
    required this.text,
    required this.tones,
    required this.question,
    this.pressed = false,
    this.ending,
  }) {
    final example = text.locale == 'ko' ? 'ja' : 'ko';
    _other = Catalog(example);
    _title(0, tones.onActive);
    _start();
    origin = opening;
    _scenes();
    length = end + (ending == null ? 0 : 400);
  }

  static const opening = 1130.0;
  static const startKey = Rect.fromLTWH(24, 718, 1088, 100);

  static double startSize(Catalog text) =>
      fitRows([text('first_run.start')], text.locale, 1048, 56);

  final Catalog text;
  final Tones tones;
  final Question question;
  final bool pressed;
  final Ending? ending;
  late final Catalog _other;
  late final double length;
  late final double asked;
  double revealed = double.infinity;
  final stops = <double>[];
  final _titles = <(double, Color?)>[];
  final _root = Node(_full);
  final _icons = <Node>[];
  final _slots = <Node>[];
  final _tiles = <Scene, Node>{};
  double sway = 0;
  late final Node _startKey;

  set waiting(bool value) => _startKey.hidden = value;

  String get _locale => text.locale;
  Color get _wave =>
      tones.dark ? const Color(0xffa8687f) : const Color(0xffffb0ac);
  List<(String, Color)> get _friends => tones.dark
      ? const [
          ('Milo', Color(0xff31485a)),
          ('Coco', Color(0xff6b4540)),
          ('Lumi', Color(0xff4a4272)),
        ]
      : const [
          ('Milo', Color(0xffd9eef3)),
          ('Coco', Color(0xffffdccf)),
          ('Lumi', Color(0xffe4e0f5)),
        ];

  Color? titleAt(double time) =>
      _titles.lastWhere((entry) => entry.$1 <= time).$2;

  void _title(double time, Color? ink) => _titles.add((time + origin, ink));

  void paint(Canvas canvas, double time) => _root.paint(canvas, time, tones.on);

  void _start() {
    final page = _root.add(Node(_full));
    final field = page.add(Node(_full, fill: tones.active));
    for (final (word, at, size, way, color) in [
      ('Puri', const Offset(34, 39), 372.0, -1, tones.onActive),
      ('Puly', const Offset(34, 351.5), 372.0, 1, tones.onActive),
      ('<3', const Offset(770, 231.6), 290.0, 1, tones.soft),
    ]) {
      final glyphs = Glyphs.styled(word, bigWordStyle(size));
      final node = page.add(
        Node(
          at & Size(glyphs.width, glyphs.height),
          ink: color,
          draw: (canvas, _, ink) =>
              glyphs.paint(canvas, Offset(way * 14 * sway, 0), ink),
        ),
      );
      to(
        node,
        80,
        1050,
        dx: (word == 'Puri' ? -1 : 1) * designWidth,
        ease: Ease.glide,
      );
    }
    final label = Glyphs(
      text('first_run.start'),
      language: _locale,
      size: startSize(text),
      height: 1.2,
    );
    final key = _startKey = page.add(
      Node(
        startKey,
        radius: 26,
        depth: 16,
        fill: tones.face,
        ink: tones.primary,
        edge: tones.activeEdge,
        draw: label.centre,
      ),
    );
    if (pressed) {
      at(key, dy: 16, depth: 0);
    }
    to(
      key,
      0,
      110,
      dy: 16,
      depth: 0,
      fill: tones.primary,
      ink: tones.onPrimary,
      ease: Ease.out,
    );
    to(key, 170, 260, opacity: 0, ease: Ease.out);
    to(field, 120, 260, fill: tones.primary, ease: Ease.out);
    to(page, opening + 450, 0, opacity: 0);
  }

  void _scenes() {
    for (final box in [
      for (final scene in Scene.values.where((scene) => scene.docks))
        scene.tile,
      _room,
      _deck,
    ]) {
      _slots.add(_slot(box));
    }
    final ending = this.ending;
    final room = ending == null ? null : _picture(_room, ending);
    final deck = ending == null ? null : _picture(_deck, ending);
    _root.children.insertAll(0, [..._slots, ?room, ?deck, _bar()]);

    var time = 0.0;
    time = _talk(time);
    time = _trans(time);
    time = _listen(time);
    time = _captions(time);
    time = _photo(time);
    time = _voice(time);
    time = _link(time);
    time = _puri(time);

    stops.add(time + origin);
    final sheet = _open(null, time, tones.bg, _deck, null);
    final keys = _ask(time + 260, sheet);
    asked = time + 1500 + origin;
    stops.add(asked);
    if (ending == null) {
      end = asked;
      return;
    }
    final answered = asked - origin;
    _chosen(answered + 60, keys, ending);
    time = answered + 520;
    stops.add(time + origin);
    _fold(sheet, time, _deck, tones.surface);
    revealed = time + 330 + origin;
    for (final (index, node) in [deck!, room!].indexed) {
      final start = time + 330 + index * 80;
      at(node, opacity: 0, dy: 40);
      to(node, start, 260, opacity: 1, ease: Ease.out);
      to(node, start, 420, dy: 0, ease: Ease.back);
    }
    off(time + 500, _slots.skip(4));
    to(sheet.node, time + 560, 200, opacity: 0, ease: Ease.out);
    _ready(time + 760);
  }

  Node _slot(Rect box) => Node(
    box,
    draw: (canvas, size, _) {
      final shape = RRect.fromRectAndRadius(
        Offset.zero & size,
        const Radius.circular(panelRadius),
      );
      canvas
        ..drawRRect(shape, Paint()..color = tones.edge)
        ..save()
        ..clipRRect(shape)
        ..drawRRect(
          shape.shift(const Offset(0, 8)),
          Paint()..color = tones.well,
        )
        ..restore();
    },
  );

  Node _picture(Rect box, Ending ending) => Node(
    box,
    draw: (canvas, size, ink) {
      final dashboard = ending.dashboard;
      if (dashboard == null) {
        return;
      }
      canvas.drawImageRect(
        dashboard,
        Rect.fromLTRB(
          box.left * ending.scale,
          box.top * ending.scale,
          box.right * ending.scale,
          box.bottom * ending.scale,
        ),
        Offset.zero & size,
        Paint()
          ..filterQuality = FilterQuality.medium
          ..color = Color.fromRGBO(0, 0, 0, ink.a),
      );
    },
  );

  Node _bar() {
    const width = designWidth / 4;
    final bar = Node(
      const Rect.fromLTWH(0, designHeight - barHeight, designWidth, barHeight),
      fill: tones.bg,
      draw: (canvas, size, _) {
        final line = Paint()..color = tones.line;
        canvas.drawRect(Rect.fromLTWH(0, 0, size.width, 1), line);
        for (var index = 1; index < 4; index++) {
          canvas.drawRect(
            Rect.fromLTWH(index * width, 1, 1, size.height - 1),
            line,
          );
        }
      },
    );
    for (final (index, icon) in _tabs.indexed) {
      final glyph = Glyphs.icon(icon, 30);
      final inset = index == 0 ? 0.0 : 1.0;
      _icons.add(
        bar.add(
          Node(
            Rect.fromLTWH(
              index * width + inset,
              1,
              width - inset,
              barHeight - 1,
            ),
            ink: index == 0 ? tones.primary : tones.label,
            draw: glyph.centre,
          ),
        ),
      );
    }
    return bar;
  }

  Rect _gear(int tab) => Rect.fromCenter(
    center: Offset(designWidth / 4 * (tab + .5), 810),
    width: 60,
    height: 60,
  );

  _Sheet _open(Scene? scene, double time, Color fill, Rect from, Color? title) {
    final docks = scene?.docks ?? false;
    final node = Node(
      from,
      radius: 16,
      fill: fill,
      ink: docks ? tones.onPrimary : null,
      edge: docks ? tones.activeEdge : null,
    );
    if (docks) {
      _tiles[scene!] = node;
      final face = node.add(_face(scene));
      at(face, opacity: 0);
    }
    _root.add(node);
    show(time, node);
    to(node, time, 440, box: _full, radius: 0);
    _title(time + 260, title);
    final page = node
        .add(Node.filling(clip: true))
        .add(Node(_full, ink: tones.on, origin: Offset.zero));
    return _Sheet(node, page);
  }

  Node _face(Scene scene) {
    final icon = Glyphs.icon(scene.icon!, 80);
    final label = Glyphs(scene.label(text), language: _locale, size: 32);
    return Node.filling(
      draw: (canvas, size, ink) {
        final top = (size.height - 90 - label.height) / 2;
        icon.paint(canvas, Offset((size.width - icon.width) / 2, top), ink);
        label.paint(
          canvas,
          Offset((size.width - label.width) / 2, top + 90),
          ink,
        );
      },
    );
  }

  void _fold(_Sheet sheet, double time, Rect into, Color? fill) {
    to(
      sheet.page,
      time,
      520,
      sx: into.width / designWidth,
      sy: into.height / designHeight,
      ease: Ease.glide,
    );
    to(sheet.page, time + 60, 260, opacity: 0, ease: Ease.out);
    _title(time, null);
    if (fill != null) {
      to(
        sheet.node,
        time,
        540,
        box: into,
        radius: 16,
        fill: fill,
        ease: Ease.glide,
      );
    }
  }

  double _next(Scene scene, _Sheet sheet, double time, double length) {
    final leave = time + length;
    final node = sheet.node;
    if (scene.docks) {
      _fold(sheet, leave, scene.tile, null);
      to(
        node,
        leave,
        620,
        box: scene.tile,
        radius: 16,
        dy: 10,
        depth: 6,
        ease: Ease.glide,
      );
      to(
        node,
        leave + 340,
        260,
        fill: tones.active,
        ink: tones.onActive,
        ease: Ease.out,
      );
      to(node, leave, 60, rim: tones.bg, ease: Ease.linear);
      to(
        node,
        leave + 520,
        100,
        rim: tones.bg.withValues(alpha: 0),
        ease: Ease.linear,
      );
      to(node.children.first, leave + 360, 260, opacity: 1, ease: Ease.out);
      off(leave + 540, [_slots[scene.index]]);
    } else {
      _fold(sheet, leave, _gear(scene.tab), tones.primary);
      to(node, leave + 540, 140, scale: 0, ease: Ease.into);
      final icon = _icons[scene.tab];
      to(
        icon,
        leave + 600,
        110,
        scale: 1.5,
        ink: tones.primary,
        ease: Ease.out,
      );
      to(icon, leave + 710, 300, scale: 1, ink: tones.label, ease: Ease.back);
    }
    return leave + 480;
  }

  void _ready(double time) {
    var last = time;
    for (final (index, scene) in _docked.indexed) {
      final node = _tiles[scene]!;
      last = time + index * 95;
      to(node, last, 180, fill: tones.tonal, ink: tones.label, ease: Ease.out);
      to(node, last, 280, dy: 0, depth: 16, edge: tones.edge, ease: Ease.back);
    }
    final talk = _tiles[Scene.talk]!;
    to(talk, last + 330, 150, dy: -12, depth: 28, ease: Ease.rise);
    to(talk, last + 480, 300, dy: 0, depth: 16, ease: Ease.back);
  }

  void _head(Scene scene, double time, Color ink, Node page) {
    const size = 54.0;
    final label = Glyphs(
      scene.label(text),
      language: _locale,
      size: size,
      height: 1,
    );
    final icon = switch (scene.icon) {
      final icon? => Glyphs.icon(icon, size * 1.15),
      null => null,
    };
    final shift = icon == null ? 0.0 : size * 1.39;
    final node = page.add(
      Node(
        Rect.fromLTWH(
          62,
          112 - size * .6,
          shift + label.width,
          icon == null ? size : size * 1.15,
        ),
        ink: ink,
        draw: (canvas, size, ink) {
          icon?.paint(canvas, Offset.zero, ink);
          label.paint(
            canvas,
            Offset(shift, (size.height - label.height) / 2),
            ink,
          );
        },
      ),
    );
    rise(node, time, 50, 360);
  }

  Letters _say(
    Node page,
    List<String> rows, {
    required double largest,
    required double y,
    double width = 1000,
    double x = designWidth / 2,
    Side side = Side.centre,
    String? language,
    Color? ink,
    Color? mark,
  }) {
    final spoken = language ?? _locale;
    final letters = Letters(
      rows,
      language: spoken,
      size: fitRows(rows, spoken, width, largest),
      x: x,
      y: y,
      side: side,
      ink: ink,
      mark: mark,
    );
    page.add(letters.node);
    return letters;
  }

  void _pop(
    Iterable<Node> letters,
    double size,
    double time, [
    double span = 420,
    double by = .7,
  ]) {
    final all = letters.toList();
    for (final (index, letter) in all.indexed) {
      final start = time + span * index / all.length;
      at(letter, opacity: 0, dy: size * by, scale: .7);
      to(letter, start, 140, opacity: 1, ease: Ease.out);
      to(letter, start, 340, dy: 0, scale: 1, ease: Ease.back);
    }
  }

  void _tell(
    Scene scene,
    double time,
    double second,
    Node page, {
    required double y,
    Color? ink,
    double width = 1000,
    double largest = 118,
  }) {
    final rows = [
      for (final part in text('first_run.scene.${scene.name}').split('|'))
        part.trim(),
    ];
    final letters = _say(
      page,
      rows,
      largest: largest,
      width: width,
      x: 64,
      y: y,
      side: Side.left,
      ink: ink,
    );
    if (rows.length < 2) {
      _pop(letters.all, letters.size, time);
      return;
    }
    for (final (index, line) in letters.lines.indexed) {
      _pop(line, letters.size, index == 0 ? time : second, 260);
    }
  }

  void _underline(Letters letters, double time) {
    for (final (index, mark) in letters.marks.indexed) {
      at(mark, sx: 0);
      to(mark, time + index * 110, 420, sx: 1);
    }
  }

  static double _chance(num seed) {
    final value = math.sin(seed * 127.1 + 11.7) * 43758.5453;
    return value - value.floorToDouble();
  }

  double _talk(double time) {
    stops.add(time + origin);
    final sheet = _open(
      Scene.talk,
      time,
      tones.primary,
      _full,
      tones.onPrimary,
    );
    final page = sheet.page;
    _head(Scene.talk, time + 280, tones.onPrimary, page);
    final spoken = _say(
      page,
      [text('first_run.story.ask')],
      largest: 170,
      y: 350,
      ink: tones.onPrimary,
    );
    const high = 300.0;
    final start = time + 300;
    for (final (index, letter) in spoken.all.indexed) {
      if (letter.draw == null) {
        continue;
      }
      final x = spoken.centreOf(letter).dx;
      final y = spoken.node.box.center.dy;
      final width = math.min(46.0, spoken.size * .32);
      final bar = page.add(
        Node(
          Rect.fromCenter(center: Offset(x, y), width: width, height: high),
          radius: 999,
          fill: tones.onPrimary,
        ),
      );
      final from = start + index * 26;
      at(bar, opacity: 0, sy: width / high);
      to(bar, from, 60, opacity: 1, ease: Ease.out);
      for (var beat = 0; beat < 6; beat++) {
        to(
          bar,
          from + beat * 135,
          135,
          sy:
              .2 +
              .8 *
                  _chance(index * 7 + beat) *
                  math.sin(math.pi * (beat + 1) / 7),
          ease: Ease.soft,
        );
      }
      final turn = start + 840 + index * 46;
      to(bar, turn, 130, sy: width / high, ease: Ease.into);
      to(bar, turn + 120, 60, opacity: 0, ease: Ease.out);
      at(letter, opacity: 0, scale: .3);
      to(letter, turn + 90, 80, opacity: 1, ease: Ease.out);
      to(letter, turn + 90, 340, scale: 1, ease: Ease.back);
    }
    _tell(
      Scene.talk,
      time + 420,
      time + 1300,
      page,
      y: 660,
      ink: tones.onPrimary,
    );
    return _next(Scene.talk, sheet, time, 2550);
  }

  double _trans(double time) {
    stops.add(time + origin);
    final sheet = _open(Scene.trans, time, tones.bg, Scene.trans.tile, null);
    final page = sheet.page;
    _head(Scene.trans, time + 280, tones.label, page);
    _tell(Scene.trans, time + 420, time + 1250, page, y: 318);
    _cards(page, time + 420, time + 1150);
    return _next(Scene.trans, sheet, time, 2500);
  }

  void _cards(Node page, double time, double flip) {
    List<String> letters(Catalog text) => [
      for (final letter in text('first_run.story.ask').characters)
        if (letter.trim().isNotEmpty) letter,
    ];

    const gap = 12.0;
    final own = letters(text);
    final other = letters(_other);
    final count = math.max(own.length, other.length);
    final width = math.min(128.0, 1010 / count - gap);
    final height = width * 1.2;
    double left(int total, int index) =>
        designWidth / 2 -
        (total * (width + gap) - gap) / 2 +
        index * (width + gap);

    Node face(
      String letter,
      String language,
      Color fill,
      Color ink,
      Color edge,
    ) {
      final glyph = Glyphs(
        letter,
        language: language,
        size: width * .72,
        height: 1.2,
      );
      return Node(
        Rect.fromLTWH(0, 0, width, height),
        radius: width * .16,
        depth: 14,
        fill: fill,
        ink: ink,
        edge: edge,
        draw: glyph.centre,
      );
    }

    for (var index = 0; index < count; index++) {
      final home = left(count, index);
      final from = left(own.length, math.min(index, own.length - 1)) - home;
      final into = left(other.length, math.min(index, other.length - 1)) - home;
      final card = page.add(
        Node(Rect.fromLTWH(home, 640 - height / 2, width, height)),
      );
      final turn = flip + index * 72;
      at(card, dx: from);
      to(card, turn, 150, dx: (from + into) / 2, dy: -34, ease: Ease.rise);
      to(card, turn + 150, 280, dx: into, dy: 0, ease: Ease.back);
      if (index < own.length) {
        final front = card.add(
          face(own[index], _locale, tones.face, tones.on, tones.container),
        );
        rise(front, time + index * 42, 160, 400);
        to(front, turn, 140, sx: 0, ease: Ease.into);
      }
      if (index < other.length) {
        final back = card.add(
          face(
            other[index],
            _other.locale,
            tones.primary,
            tones.onPrimary,
            tones.activeEdge,
          ),
        );
        at(back, sx: 0);
        to(back, turn + 140, 190, sx: 1, ease: Ease.out);
      }
    }
  }

  double _listen(double time) {
    stops.add(time + origin);
    final sheet = _open(
      Scene.listen,
      time,
      tones.tonal,
      Scene.listen.tile,
      null,
    );
    final page = sheet.page;
    const source = Offset(-70, 430);
    const near = 40.0;
    const far = 1400.0;
    const span = 1650.0;
    final start = time + 300;
    for (var index = 0; index < 4; index++) {
      final share = const [1, .55, .85, .5][index];
      final from = start + index * 380;
      final ring = page.add(
        Node(
          Rect.fromCircle(center: source, radius: near),
          ink: _wave,
          draw: (canvas, size, ink) => canvas.drawCircle(
            size.center(Offset.zero),
            size.width / 2,
            Paint()
              ..style = PaintingStyle.stroke
              ..strokeWidth =
                  share *
                  (84 + (40 - 84) * (size.width / 2 - near) / (far - near))
              ..color = ink,
          ),
        ),
      );
      at(ring, opacity: 0);
      to(ring, from, 90, opacity: 1, ease: Ease.out);
      to(
        ring,
        from,
        span,
        box: Rect.fromCircle(center: source, radius: far),
        ease: Ease.linear,
      );
      to(ring, from + span * .45, span * .55, opacity: 0, ease: Ease.linear);
    }
    _head(Scene.listen, time + 280, tones.label, page);
    final heard = _say(
      page,
      [_other('first_run.story.reply')],
      largest: 160,
      x: 64,
      y: 340,
      side: Side.left,
      language: _other.locale,
    );
    for (final letter in heard.all) {
      final away = heard.centreOf(letter) - source;
      final distance = away.distance;
      final way = away / distance;
      final when = start + (distance - near) / (far - near) * span;
      at(letter, opacity: 0, dx: way.dx * -70, dy: way.dy * -70, scale: .5);
      to(letter, when, 110, opacity: 1, ease: Ease.out);
      to(letter, when, 340, dx: 0, dy: 0, scale: 1, ease: Ease.back);
      for (var wave = 1; wave < 3; wave++) {
        final push = when + wave * 380;
        to(letter, push, 100, dx: way.dx * 16, dy: way.dy * 16, ease: Ease.out);
        to(letter, push + 100, 260, dx: 0, dy: 0, ease: Ease.soft);
      }
    }
    _tell(Scene.listen, time + 480, time + 1150, page, y: 660);
    return _next(Scene.listen, sheet, time, 2300);
  }

  double _captions(double time) {
    stops.add(time + origin);
    final sheet = _open(
      Scene.captions,
      time,
      tones.primary,
      Scene.captions.tile,
      tones.onPrimary,
    );
    final page = sheet.page;
    final goggles = page.add(
      Node(_full, origin: const Offset(.5, 400 / designHeight)),
    );
    goggles
      ..add(
        Node(const Rect.fromLTWH(-200, 340, 1536, 130), fill: tones.activeEdge),
      )
      ..add(
        Node(
          const Rect.fromLTWH(88, 170, 960, 470),
          radius: 150,
          spread: 22,
          fill: _Rose.field,
          edge: tones.face,
        ),
      );
    at(goggles, dy: 800);
    to(goggles, time + 240, 480, dy: 0, ease: Ease.back);
    to(goggles, time + 880, 620, scale: 3, ease: Ease.glide);
    _head(Scene.captions, time + 1150, _Rose.head, page);
    _title(time + 1000, _Rose.head);
    _tell(
      Scene.captions,
      time + 1200,
      time + 1550,
      page,
      y: 318,
      ink: _Rose.ink,
    );
    final caption = _say(
      page,
      [text('first_run.story.reply')],
      largest: 150,
      width: 980,
      y: 660,
      ink: _Rose.caption,
    ).node;
    at(caption, opacity: 0, scale: .3);
    to(caption, time + 1550, 140, opacity: 1, ease: Ease.out);
    to(caption, time + 1550, 460, scale: 1, ease: Ease.back);
    return _next(Scene.captions, sheet, time, 2800);
  }

  double _photo(double time) {
    stops.add(time + origin);
    final sheet = _open(
      Scene.photo,
      time,
      tones.skin,
      _gear(Scene.photo.tab),
      null,
    );
    final page = sheet.page;
    _head(Scene.photo, time + 280, tones.on, page);
    const centre = Offset(730, 375);
    const width = 600.0;
    const height = width * .736;
    final shop = page.add(
      Node(
        Rect.fromCenter(center: centre, width: width, height: height),
        radius: 18,
        fill: tones.panel.withValues(alpha: 0),
        edge: tones.container,
      ),
    );
    final scenery = ShopPainter(tones);
    shop.add(
      Node(
        const Rect.fromLTWH(24, 24, width - 48, height - 48),
        radius: 6,
        clip: true,
        draw: (canvas, size, _) {
          canvas
            ..save()
            ..scale(size.width / 288, size.height / 212);
          scenery.paint(canvas, const Size(288, 212));
          canvas.restore();
        },
      ),
    );
    const boardWidth = width * .56;
    const boardHeight = width * .17;
    final board = shop.add(
      Node(
        const Rect.fromLTWH(
          (width - boardWidth) / 2,
          height * .27,
          boardWidth,
          boardHeight,
        ),
        radius: 14,
        clip: true,
        fill: tones.panel,
      ),
    );
    Letters sign(Catalog text, {Color? mark}) => _say(
      board,
      [text('first_run.story.sign')],
      largest: boardHeight * .72,
      width: boardWidth * .84,
      x: boardWidth / 2,
      y: boardHeight / 2,
      language: text.locale,
      mark: mark,
    );
    final before = sign(_other);
    final after = sign(text, mark: tones.stroke);
    rise(shop, time + 300, 120, 420);

    final finder = page.add(
      Node(
        Rect.fromCenter(center: centre, width: 690, height: 530),
        ink: tones.primary,
        draw: _finder,
      ),
    );
    at(finder, opacity: 0, scale: 1.35);
    to(finder, time + 560, 160, opacity: 1, ease: Ease.out);
    to(finder, time + 560, 420, scale: 1);
    off(time + 1140, [finder]);

    final flash = sheet.node.add(Node(_full, fill: const Color(0xffffffff)));
    at(flash, opacity: 0);
    to(flash, time + 1080, 60, opacity: 1, ease: Ease.out);
    to(flash, time + 1170, 360, opacity: 0, ease: Ease.out);

    final taken = time + 1140;
    to(shop, taken, 0, fill: tones.panel, depth: 14);
    to(shop, taken + 60, 420, turn: -4 * math.pi / 180, ease: Ease.back);
    for (final (index, letter) in before.all.indexed) {
      to(
        letter,
        taken + 380 + index * 45,
        150,
        opacity: 0,
        dy: before.size * .7,
        ease: Ease.out,
      );
    }
    for (final (index, letter) in after.all.indexed) {
      at(letter, opacity: 0, dy: after.size * -.7);
      to(
        letter,
        taken + 450 + index * 45,
        220,
        opacity: 1,
        dy: 0,
        ease: Ease.back,
      );
    }
    _underline(after, taken + 700);
    _tell(
      Scene.photo,
      time + 1300,
      time + 1560,
      page,
      y: 712,
      width: 540,
      largest: 100,
    );
    return _next(Scene.photo, sheet, time, 2600);
  }

  static void _finder(Canvas canvas, Size size, Color ink) {
    final paint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 12
      ..color = ink;
    final corner = Path()
      ..moveTo(6, 86)
      ..lineTo(6, 26)
      ..arcToPoint(const Offset(26, 6), radius: const Radius.circular(20))
      ..lineTo(86, 6);
    for (final (x, y) in const [(0, 0), (1, 0), (0, 1), (1, 1)]) {
      canvas
        ..save()
        ..translate(x * size.width, y * size.height)
        ..scale(x == 0 ? 1 : -1, y == 0 ? 1 : -1)
        ..drawPath(corner, paint)
        ..restore();
    }
  }

  double _voice(double time) {
    stops.add(time + origin);
    final sheet = _open(
      Scene.voice,
      time,
      tones.bg,
      _gear(Scene.voice.tab),
      null,
    );
    final page = sheet.page;
    _head(Scene.voice, time + 280, tones.label, page);
    final command = _say(
      page,
      [
        text('settings.voice.quote', {
          'text': text('settings.voice.say.captions'),
        }),
      ],
      largest: 150,
      x: 64,
      y: 300,
      side: Side.left,
      mark: tones.stroke,
    );
    _pop(command.all, command.size, time + 420, 560, .3);
    _underline(command, time + 980);
    final face = _face(Scene.captions);
    final key = page.add(
      Node(
        const Rect.fromLTWH(770, 450, 300, 270),
        radius: 18,
        depth: 18,
        fill: tones.tonal,
        ink: tones.label,
        edge: tones.edge,
      )..children.add(face),
    );
    rise(key, time + 420, 160, 420);
    to(
      key,
      time + 1300,
      110,
      dy: 13,
      depth: 5,
      fill: tones.primary,
      ink: tones.onPrimary,
      edge: tones.activeEdge,
      ease: Ease.out,
    );
    _tell(Scene.voice, time + 560, time + 1300, page, y: 620, width: 640);
    return _next(Scene.voice, sheet, time, 2350);
  }

  double _link(double time) {
    stops.add(time + origin);
    final sheet = _open(
      Scene.link,
      time,
      tones.primary,
      _gear(Scene.link.tab),
      tones.onPrimary,
    );
    final page = sheet.page;
    _head(Scene.link, time + 280, tones.onPrimary, page);
    const own = Offset(300, 330);
    const size = 76.0;
    for (final (index, (name, color)) in _friends.indexed) {
      final there = Offset(740, 190 + index * 140);
      final way = there - own;
      final wire = page.add(
        Node(
          Rect.fromLTWH(own.dx, own.dy - 6, way.distance, 12),
          radius: 6,
          fill: tones.onPrimary.withValues(alpha: .6),
          origin: const Offset(0, .5),
        ),
      );
      at(wire, sx: 0, turn: way.direction);
      to(wire, time + 520 + index * 120, 300, sx: 1);
      final label = Glyphs(name, language: 'en', size: size, height: 1.2);
      grow(
        page.add(
          Node(
            Rect.fromLTWH(
              730,
              there.dy - size * .75,
              label.width + size * .8,
              size * 1.5,
            ),
            radius: size * .34,
            fill: color,
            ink: tones.on,
            draw: label.centre,
          ),
        ),
        time + 700 + index * 120,
      );
      final voice = page.add(
        Node(
          Rect.fromCircle(center: there, radius: 20),
          radius: 20,
          fill: tones.onPrimary,
        ),
      );
      at(voice, opacity: 0);
      for (var turn = 0; turn < 2; turn++) {
        final start = time + 1080 + index * 110 + turn * 560;
        to(voice, start, 0, opacity: 1, dx: 0, dy: 0);
        to(voice, start, 420, dx: -way.dx, dy: -way.dy, ease: Ease.soft);
        to(voice, start + 420, 0, opacity: 0);
      }
    }
    final letter = Glyphs(
      text('first_run.story.letter'),
      language: _locale,
      size: 110,
      height: 1.2,
    );
    grow(
      page.add(
        Node(
          Rect.fromCircle(center: own, radius: 104),
          radius: 104,
          fill: tones.face,
          ink: tones.primary,
          draw: letter.centre,
        ),
      ),
      time + 340,
    );
    _tell(
      Scene.link,
      time + 480,
      time + 1000,
      page,
      y: 690,
      largest: 110,
      ink: tones.onPrimary,
    );
    return _next(Scene.link, sheet, time, 2450);
  }

  double _puri(double time) {
    stops.add(time + origin);
    final sheet = _open(
      Scene.puri,
      time,
      tones.tonal,
      _gear(Scene.puri.tab),
      null,
    );
    final page = sheet.page;
    final asleep = _say(
      page,
      ['Zzz...'],
      largest: 200,
      y: 340,
      language: 'en',
      ink: tones.label,
    );
    _pop(asleep.all, asleep.size, time + 260);
    leave(time + 1000, -90, asleep.node);
    final hello = _say(
      page,
      [text('agent_chat.greeting.first')],
      largest: 150,
      y: 340,
    );
    _pop(hello.all, hello.size, time + 1120, 380);
    if (hello.under('Puri', tones.stroke) case final mark?) {
      at(mark, sx: 0);
      to(mark, time + 1640, 420, sx: 1);
    }
    _tell(Scene.puri, time + 480, time + 1250, page, y: 650);
    return _next(Scene.puri, sheet, time, 2550);
  }

  Node _word(Node page, Word word, Color ink) {
    final glyphs = Glyphs(
      word.text,
      language: _locale,
      size: word.size,
      height: 1.2,
    );
    return page.add(
      Node(
        word.at & Size(glyphs.width, glyphs.height),
        ink: ink,
        origin: const Offset(0, .5),
        draw: (canvas, _, ink) => glyphs.paint(canvas, Offset.zero, ink),
      ),
    );
  }

  _Keys _ask(double time, _Sheet sheet) {
    final page = sheet.page;
    final ending = this.ending;
    rise(_word(page, question.own, tones.on), time, 90);
    final swap = page.add(
      Node(
        Question.swap,
        ink: tones.skin,
        draw: (canvas, size, ink) {
          canvas
            ..save()
            ..scale(size.width / 24, size.height / 24)
            ..drawPath(Drawn.swap.path, Paint()..color = ink)
            ..restore();
        },
      ),
    );
    grow(swap, time + 120, 420);
    at(swap, turn: -math.pi);
    to(swap, time + 120, 520, turn: 0, ease: Ease.back);
    final other = _word(
      page,
      ending == null ? question.unknown : question.other(ending.code),
      ending == null ? tones.skin : tones.label,
    );
    rise(other, time + 200, 90);

    Node key(Rect box, String label, double size, double depth, Color ink) {
      final glyphs = Glyphs(label, language: _locale, size: size, height: 1.2);
      return page.add(
        Node(
          box,
          radius: 18,
          depth: depth,
          fill: tones.face,
          ink: ink,
          edge: tones.container,
          draw: glyphs.centre,
        ),
      );
    }

    final keys = [
      for (final (index, code) in question.codes.indexed)
        key(
          question.key(index),
          shortLanguage(text, code),
          question.keySize(index),
          14,
          tones.on,
        ),
    ];
    for (final (index, node) in keys.indexed) {
      rise(node, time + 300 + index * 70, 120, 420);
    }
    final more = key(Question.more, text('first_run.more'), 24, 7, tones.label);
    rise(more, time + 620, 80);
    return _Keys(other, keys, more);
  }

  void _chosen(double time, _Keys keys, Ending ending) {
    to(keys.other, time, 160, ink: tones.on, ease: Ease.out);
    to(keys.other, time, 90, scale: 1.06, ease: Ease.out);
    to(keys.other, time + 90, 240, scale: 1, ease: Ease.back);
    final chosen = keys.keys[ending.key];
    if (pressed) {
      to(chosen, time - 60, 0, dy: 14, depth: 0);
    }
    to(
      chosen,
      time,
      110,
      dy: 14,
      depth: 0,
      fill: tones.primary,
      ink: tones.onPrimary,
      ease: Ease.out,
    );
    final rest = [
      for (final node in keys.keys)
        if (node != chosen) node,
      keys.more,
    ];
    for (final (index, node) in rest.indexed) {
      to(
        node,
        time + 170 + index * 25,
        220,
        opacity: 0,
        dy: 40,
        ease: Ease.into,
      );
    }
  }
}

final class _Sheet {
  const _Sheet(this.node, this.page);

  final Node node;
  final Node page;
}

final class _Keys {
  const _Keys(this.other, this.keys, this.more);

  final Node other;
  final List<Node> keys;
  final Node more;
}
