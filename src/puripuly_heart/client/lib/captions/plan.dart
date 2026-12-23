import 'dart:math' as math;
import 'dart:ui';

import 'caption_column.dart';
import 'scene.dart';

const captionLineHeight = 1.24;

final class CaptionScale {
  const CaptionScale(
    this.width,
    this.height,
    this.primary,
    this.secondary,
    this.across,
    this.down,
    this.radius,
    this.gap,
  );

  factory CaptionScale.of(Size size) => _all.firstWhere(
    (scale) =>
        scale.width == size.width.round() &&
        scale.height == size.height.round(),
    orElse: () => _medium,
  );

  static const _medium = CaptionScale(1344, 336, 41, 25, 22, 10, 16, 10);
  static const _all = [
    CaptionScale(640, 160, 20, 12, 10, 2, 10, 4),
    CaptionScale(960, 240, 29, 18, 14, 6, 12, 6),
    CaptionScale(1152, 288, 35, 21, 18, 8, 14, 8),
    _medium,
    CaptionScale(1600, 400, 50, 30, 26, 12, 18, 12),
    CaptionScale(1792, 448, 56, 34, 30, 14, 20, 14),
  ];

  final int width;
  final int height;
  final double primary;
  final double secondary;
  final double across;
  final double down;
  final double radius;
  final double gap;
}

final class CaptionLine {
  const CaptionLine(
    this.text, {
    required this.main,
    this.promoted = false,
    this.size = 0,
    this.readingSize = 0,
    this.fit = 1,
  });

  final CaptionText text;
  final bool main;
  final bool promoted;
  final double size;
  final double readingSize;
  final double fit;

  int get rows => main ? 2 : 1;
}

final class CaptionSlot {
  const CaptionSlot(
    this.block, {
    required this.main,
    required this.sub,
    this.width = 0,
  });

  final CaptionBlock block;
  final CaptionLine? main;
  final CaptionLine? sub;
  final double width;

  bool get annotated =>
      (main?.text.annotated ?? false) || (sub?.text.annotated ?? false);

  bool get keepsSub =>
      sub != null ||
      block.bilingual &&
          main != null &&
          (!main!.promoted || block.peer && main!.text.annotated);
}

final class CaptionPlan {
  const CaptionPlan({
    required this.size,
    required this.scale,
    required this.slots,
    required this.editing,
    required this.opacity,
    required this.lower,
    required this.divided,
  });

  final Size size;
  final CaptionScale scale;
  final List<CaptionSlot> slots;
  final bool editing;
  final double opacity;
  final bool lower;
  final bool divided;

  double get slotHeight => (size.height - scale.gap) / 2;
  double get textWidth => size.width - 2 * scale.across;
  double top(int index) => (lower ? 1 : index) * (slotHeight + scale.gap);
}

double estimatedWidth(String text, double size) {
  var width = 0.0;
  for (final rune in text.runes) {
    width += switch (rune) {
      _ when String.fromCharCode(rune).trim().isEmpty => .32,
      >= 0x1F000 && <= 0x1FAFF => 1.15,
      _ when isCjk(rune) => 1,
      _ when _marks.contains(rune) => .38,
      _ when _narrow.contains(rune) => .42,
      < 0x80 => .62,
      _ => 1,
    };
  }
  return width * size;
}

final _marks = '.,;:!?\'"-–—()[]{}·…'.runes.toSet();
final _narrow = 'ilI|'.runes.toSet();

typedef _Turn = ({bool peer, String occupant, int order});

final class CaptionPlanner {
  final _widths = <(String, _Turn), double>{};
  final _fits = <(_Turn, bool), double>{};
  final _tokens = <_Turn, int>{};
  int _serial = 0;
  int epoch = 0;
  List<CaptionTurn> turns = const [];

  void forgetWidths() => _widths.clear();

  void pass(CaptionPlan plan) {
    if (_tokens.isEmpty) {
      return;
    }
    final present = {for (final slot in plan.slots) _turn(slot.block)};
    _tokens.removeWhere((turn, _) => !present.contains(turn));
    if (_tokens.isEmpty) {
      epoch++;
    }
  }

  void settle(CaptionPlan plan, {required bool moving}) {
    if (!moving || plan.slots.isEmpty) {
      epoch++;
    }
    turns = [
      for (final (index, slot) in plan.slots.indexed)
        (
          token: _tokens[_turn(slot.block)] ??= ++_serial,
          top: plan.top(index),
          expiry: slot.block.expiry,
        ),
    ];
    final present = {for (final slot in plan.slots) _turn(slot.block)};
    _tokens.removeWhere((turn, _) => !present.contains(turn));
  }

  static _Turn _turn(CaptionBlock block) =>
      (peer: block.peer, occupant: block.occupant, order: block.order);

  CaptionPlan plan(
    CaptionScene scene, {
    required Size size,
    required bool editing,
    required double opacity,
    required bool swapped,
  }) {
    final scale = CaptionScale.of(size);
    final slots = [
      for (final block in scene.blocks) ?_slot(block, swapped: swapped),
    ].take(2).toList();
    _widths.removeWhere(
      (key, _) => !slots.any(
        (slot) => slot.block.id == key.$1 && _turn(slot.block) == key.$2,
      ),
    );
    _fits.removeWhere(
      (key, _) => !slots.any((slot) => _turn(slot.block) == key.$1),
    );
    return CaptionPlan(
      size: size,
      scale: scale,
      slots: [
        for (final slot in slots)
          _fitted(slot, scale, size.width, editing: editing),
      ],
      editing: editing,
      opacity: opacity,
      lower: scene.lower && slots.length == 1,
      divided: scene.divided && slots.length == 2,
    );
  }

  static CaptionSlot? _slot(CaptionBlock block, {required bool swapped}) {
    final primary = block.primary.text.isEmpty ? null : block.primary;
    final secondary = block.secondary.text.isEmpty || !block.bilingual
        ? null
        : block.secondary;
    if (primary == null && secondary == null) {
      return null;
    }
    if (primary == null) {
      final own = block.active && !block.peer;
      return CaptionSlot(
        block,
        main: own ? null : CaptionLine(secondary!, main: true, promoted: true),
        sub: own ? CaptionLine(secondary!, main: false) : null,
      );
    }
    if (secondary == null || block.active && block.peer) {
      return CaptionSlot(
        block,
        main: CaptionLine(primary, main: true),
        sub: null,
      );
    }
    return CaptionSlot(
      block,
      main: CaptionLine(swapped ? secondary : primary, main: true),
      sub: CaptionLine(swapped ? primary : secondary, main: false),
    );
  }

  CaptionSlot _fitted(
    CaptionSlot slot,
    CaptionScale scale,
    double full, {
    required bool editing,
  }) {
    double base(CaptionLine line) =>
        line.main ? scale.primary : scale.secondary;
    var width = full;
    if (!editing) {
      final text = [
        for (final line in [?slot.main, ?slot.sub])
          estimatedWidth(line.text.text, base(line)),
      ].reduce(math.max);
      final key = (slot.block.id, _turn(slot.block));
      width = _widths[key] = math
          .max(
            math.max(math.min(320, full), text + 2 * scale.across + 24),
            _widths[key] ?? 0,
          )
          .clamp(1, full)
          .toDouble();
    }
    final room = math.max(1, width - 2 * scale.across) * 1.1;
    CaptionLine? fit(CaptionLine? line) {
      if (line == null) {
        return null;
      }
      final size = base(line);
      final widths = [
        for (final row in line.text.text.split('\n')) estimatedWidth(row, size),
      ];
      final key = (_turn(slot.block), line.main);
      final fit = _fits[key] = math.min(
        const [1.0, .9].firstWhere(
          (fit) =>
              widths.fold(
                0,
                (rows, width) =>
                    rows + math.max(1, (width * fit / room).ceil()),
              ) <=
              line.rows,
          orElse: () => .8,
        ),
        _fits[key] ?? 1,
      );
      return CaptionLine(
        line.text,
        main: line.main,
        promoted: line.promoted,
        size: size * (line.main && slot.annotated ? math.min(fit, .9) : fit),
        readingSize: math.max(18, size * fit * (line.main ? 22 / 41 : 18 / 25)),
        fit: fit,
      );
    }

    return CaptionSlot(
      slot.block,
      main: fit(slot.main),
      sub: fit(slot.sub),
      width: width,
    );
  }
}
