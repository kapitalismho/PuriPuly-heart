part of 'reading_text.dart';

class FixedCaptionSlot extends StatefulWidget {
  const FixedCaptionSlot({
    super.key,
    required this.primary,
    this.secondary,
    this.wrapPrimary,
  });
  final ReadingParagraph primary;
  final ReadingParagraph? secondary;
  final Widget Function(Widget, Size)? wrapPrimary;

  @override
  State<FixedCaptionSlot> createState() => _FixedCaptionSlotState();
}

class _RoleSpec {
  _RoleSpec(this.value);
  final ReadingParagraph value;

  bool sameBase(_RoleSpec other) =>
      value.text == other.value.text &&
      value.style == other.value.style &&
      value.readingSize == other.value.readingSize &&
      value.readingBand == other.value.readingBand &&
      value.align == other.value.align &&
      value.maxLines == other.value.maxLines;

  @override
  bool operator ==(Object other) =>
      other is _RoleSpec &&
      sameBase(other) &&
      listEquals(value.runs, other.value.runs);
  @override
  late final int hashCode = Object.hash(
    value.text,
    value.style,
    value.readingSize,
    value.readingBand,
    value.align,
    value.maxLines,
    Object.hashAll(value.runs),
  );
}

typedef _Environment = (Size, TextDirection, TextScaler, Locale?, double, int);
typedef _SlotKey = (_Environment, _RoleSpec, _RoleSpec?);
typedef _Placement = ({int role, int row, bool guide, double y});
typedef _Frame = ({
  bool mainGuides,
  bool subGuides,
  List<_Placement> placements,
});

class _FixedCaptionSlotState extends State<FixedCaptionSlot> {
  final _cache = <_SlotKey, _Frame>{};
  _SlotKey? _key;
  _SlotLayout? _layout;
  late _Frame _frame;
  int _fontEpoch = 0;
  bool _busy = false;
  bool _needsMeasurement = false;

  @override
  void initState() {
    super.initState();
    PaintingBinding.instance.systemFonts.addListener(_fontsChanged);
  }

  void _fontsChanged() {
    setState(() {
      _fontEpoch++;
      _cache.clear();
    });
  }

  @override
  void dispose() {
    PaintingBinding.instance.systemFonts.removeListener(_fontsChanged);
    _layout?.dispose();
    _layout = null;
    _cache.clear();
    super.dispose();
  }

  void _update(_SlotKey key) {
    final old = _key;
    if (key == old) return;
    final retain =
        old != null &&
        key.$1 == old.$1 &&
        key.$2.sameBase(old.$2) &&
        (key.$3 == null
            ? old.$3 == null
            : old.$3 != null && key.$3!.sameBase(old.$3!)) &&
        (!_frame.mainGuides || old.$2 == key.$2) &&
        (!_frame.subGuides || old.$3 == key.$3);
    _layout?.dispose();
    final layout = _layout = _SlotLayout(key);
    _key = key;
    final cached = _cache[key];
    if (cached != null) {
      _frame = cached;
    } else if (!retain) {
      _frame = layout.pending();
    }
    _needsMeasurement = cached == null && layout.hasGuides;
    _measure();
  }

  Future<void> _measure() async {
    if (_busy || !_needsMeasurement) return;
    _busy = true;
    _needsMeasurement = false;
    final layout = _layout!;
    final key = _key!;
    try {
      final frame = await layout.resolve(() => identical(_layout, layout));
      if (frame == null || !mounted || !identical(_layout, layout)) return;
      if (_cache.length == 4) _cache.remove(_cache.keys.first);
      _cache[key] = frame;
      if (frame.mainGuides ||
          frame.subGuides ||
          _frame.mainGuides ||
          _frame.subGuides) {
        setState(() => _frame = frame);
      }
    } finally {
      _busy = false;
      if (mounted && _layout != null && _needsMeasurement) _measure();
    }
  }

  @override
  Widget build(BuildContext context) {
    final direction = Directionality.of(context);
    final scaler = MediaQuery.textScalerOf(context);
    final ratio = MediaQuery.devicePixelRatioOf(context);
    final locale = Localizations.maybeLocaleOf(context);
    return LayoutBuilder(
      builder: (context, box) {
        final size = box.biggest;
        _update((
          (size, direction, scaler, locale, ratio, _fontEpoch),
          _RoleSpec(widget.primary),
          widget.secondary == null ? null : _RoleSpec(widget.secondary!),
        ));
        Widget paint(int role) => CustomPaint(
          size: size,
          painter: _SlotPainter(_layout!, _frame, role),
        );
        final main = paint(0);
        return Semantics(
          label: [
            widget.primary.text,
            if (widget.secondary != null) widget.secondary!.text,
          ].join('\n'),
          child: RepaintBoundary(
            child: Stack(
              fit: StackFit.expand,
              clipBehavior: Clip.none,
              children: [
                widget.wrapPrimary?.call(main, size) ?? main,
                if (widget.secondary != null) paint(1),
              ],
            ),
          ),
        );
      },
    );
  }
}

class _SlotPainter extends CustomPainter {
  _SlotPainter(this.layout, this.frame, this.role);
  final _SlotLayout layout;
  final _Frame frame;
  final int role;
  @override
  void paint(Canvas canvas, Size size) {
    final shaped = layout.roles[role].shape(
      role == 0 ? frame.mainGuides : frame.subGuides,
    );
    for (final p in frame.placements) {
      if (p.role != role) continue;
      final row = shaped.rows[p.row];
      (p.guide ? row.guide! : row.base).paint(canvas, Offset(0, p.y));
    }
  }

  @override
  bool shouldRepaint(_SlotPainter other) =>
      layout != other.layout || frame != other.frame || role != other.role;
}

class _SlotRole {
  _SlotRole(this.spec, _Environment env)
    : plain = _Shape(spec, env, false),
      annotated = spec.runs.isNotEmpty ? _Shape(spec, env, true) : null,
      band =
          spec.readingBand * env.$3.scale(spec.readingSize) / spec.readingSize;
  double guideEm(_Environment env) => env.$3.scale(spec.readingSize);
  final ReadingParagraph spec;
  final double band;
  final _Shape plain;
  final _Shape? annotated;
  bool get hasGuides => annotated?.hasGuides ?? false;
  _Shape shape(bool guides) => guides && hasGuides ? annotated! : plain;
  void dispose() {
    plain.dispose();
    annotated?.dispose();
  }
}

class _Shape {
  _Shape(ReadingParagraph spec, _Environment env, bool guided) {
    final width = env.$1.width;
    ReadingLayout shape(
      String text,
      List<ReadingRun> runs,
      int? lines, {
      bool row = false,
    }) {
      final result = ReadingLayout(
        ReadingParagraph(
          text: text,
          runs: runs,
          style: spec.style,
          readingSize: spec.readingSize,
          readingBand: guided ? spec.readingBand : 0,
          align: spec.align,
          maxLines: lines,
        ),
        BoxConstraints(maxWidth: width),
        env.$2,
        env.$3,
        env.$4,
        singlePhysicalRow: row,
      );
      layouts.add(result);
      return result;
    }

    final runs = guided ? spec.runs : const <ReadingRun>[];
    final all = shape(spec.text, runs, spec.maxLines);
    if (all.lines.length <= 1) {
      rows.add(_Row(all));
      return;
    }
    for (final line in all.lines) {
      final position = all.paragraph.getPositionForOffset(
        Offset(line.left + line.width / 2, line.baseline - line.ascent / 2),
      );
      final range = all.paragraph.getLineBoundary(position);
      final start = all._original(range.start);
      var end = all._original(range.end);
      while (end > start && _lineBreak.hasMatch(spec.text[end - 1])) {
        end--;
      }
      final marker = all.truncated && line.lineNumber == all.lines.length - 1;
      final sliced = <ReadingRun>[];
      var consumed = 0;
      for (final (base, reading) in runs) {
        final next = consumed + base.length;
        final a = math.max(start, consumed), b = math.min(end, next);
        if (a < b)
          sliced.add((
            base.substring(a - consumed, b - consumed),
            a == consumed && b == next ? reading : null,
          ));
        consumed = next;
        if (consumed >= end) break;
      }
      if (marker && sliced.isNotEmpty) sliced.add(('…', null));
      final text = spec.text.substring(start, end) + (marker ? '…' : '');
      rows.add(_Row(shape(text, sliced, 1, row: true)));
    }
    layouts.removeAt(0).dispose();
  }
  static final _lineBreak = RegExp(r'[\r\n\u000b\u000c\u0085\u2028\u2029]');
  final layouts = <ReadingLayout>[];
  final rows = <_Row>[];
  bool get hasGuides =>
      rows.any((r) => r.guide != null) && rows.every((r) => r.complete);
  void dispose() {
    for (final layout in layouts) {
      layout.dispose();
    }
  }
}

class _Band {
  _Band(this.envelope, this.paint);
  final Rect envelope;
  final void Function(Canvas, Offset) paint;
}

class _Row {
  _Row(ReadingLayout layout) {
    final line = layout.lines.firstOrNull;
    final boxes = layout.paragraph.inlinePlaceholderBoxes!;
    final pairs = <(_Pair, Rect)>[
      for (var i = 0; i < boxes.length; i++)
        if (!boxes[i].toRect().isEmpty) (layout.pairs[i], boxes[i].toRect()),
    ];
    complete = pairs.every(
      (p) => !p.$1.base.didExceedMaxLines && !p.$1.reading.didExceedMaxLines,
    );
    final baseline = layout.paragraph.computeDistanceToActualBaseline(
      TextBaseline.alphabetic,
    );
    final bases = [
      for (final (pair, box) in pairs)
        (
          pair.base,
          Offset(
            box.center.dx - pair.base.width / 2,
            -pair.base.computeDistanceToActualBaseline(TextBaseline.alphabetic),
          ),
        ),
    ];
    base = _Band(
      Rect.fromLTWH(
        line?.left ?? 0,
        -baseline,
        line?.width ?? 0,
        line == null
            ? layout.paragraph.preferredLineHeight
            : layout.paragraph.height,
      ),
      (canvas, offset) {
        layout.paragraph.paint(canvas, offset - Offset(0, baseline));
        for (final (painter, origin) in bases) {
          painter.paint(canvas, offset + origin);
        }
      },
    );
    if (pairs.isNotEmpty) {
      Rect? bounds;
      for (final (pair, box) in pairs) {
        final rect = Rect.fromLTWH(
          box.center.dx - pair.reading.width / 2,
          0,
          pair.reading.width,
          pair.reading.height,
        );
        bounds = bounds?.expandToInclude(rect) ?? rect;
      }
      guide = _Band(bounds!, (canvas, offset) {
        for (final (pair, box) in pairs) {
          pair.reading.paint(
            canvas,
            offset + Offset(box.center.dx - pair.reading.width / 2, 0),
          );
        }
      });
    }
  }
  late final bool complete;
  late final _Band base;
  _Band? guide;
}

class _SlotLayout {
  _SlotLayout(_SlotKey key)
    : env = key.$1,
      roles = [
        _SlotRole(key.$2.value, key.$1),
        if (key.$3 != null) _SlotRole(key.$3!.value, key.$1),
      ];
  final _Environment env;
  final List<_SlotRole> roles;
  late final _rails = _reserve();
  bool get hasGuides => roles.any((r) => r.hasGuides);
  void dispose() {
    for (final role in roles) {
      role.dispose();
    }
  }

  static const _edge = 2.0;
  static const _rowGap = 2.0;
  static const _roleGap = 3.0;

  List<List<double>> _reserve() {
    final height = env.$1.height;
    final cells = [
      for (var i = 0; i < roles.length; i++)
        for (final row in roles[i].plain.rows)
          (
            role: i,
            box: row.base.envelope,
            em: math.min(
              row.base.envelope.height,
              env.$3.scale(
                roles[i].spec.style.fontSize ?? row.base.envelope.height,
              ),
            ),
          ),
    ];
    final eligible =
        (roles.first.band > 0 ? 1 : 0) |
        (roles.length > 1 && roles.last.band > 0 ? 2 : 0);
    double guideSpace(int role, int mask) =>
        (mask & (1 << role)) == 0 ? 0.0 : _rowGap + roles[role].guideEm(env);
    double demand(int mask) {
      var h = 2 * _edge;
      int? previous;
      for (final c in cells) {
        if (previous != null) h += previous == c.role ? _rowGap : _roleGap;
        h += c.em + guideSpace(c.role, mask);
        previous = c.role;
      }
      return h;
    }

    var mask = (eligible & 2) != 0 ? 2 : eligible;
    for (final candidate in [eligible, eligible & 2, eligible & 1]) {
      if (candidate != 0 && demand(candidate) <= height) {
        mask = candidate;
        break;
      }
    }
    if ((eligible & 1) != 0 &&
        roles.first.plain.rows.length == 1 &&
        (roles.first.spec.maxLines ?? 1) > 1 &&
        demand(mask) + _rowGap + cells.first.em + guideSpace(0, mask) <=
            height) {
      cells.insert(1, cells.first);
    }
    final base = demand(0);
    final reserved = demand(mask) - base;
    final fraction = reserved == 0
        ? 0.0
        : ((height - base) / reserved).clamp(0.0, 1.0);
    final slack = math.max(0.0, height - base - reserved * fraction);
    final between = roles.length < 2
        ? 0.0
        : math.min(slack / 2, math.max(0.0, height * 0.085 - _roleGap));
    var leading = 0.0;
    double guideLeading(int role) => (mask & (1 << role)) == 0
        ? 0.0
        : math.max(0.0, roles[role].band - guideSpace(role, mask));
    for (final c in cells) {
      leading += c.box.height - c.em + guideLeading(c.role);
    }
    final restore = leading == 0
        ? 0.0
        : math.min(1.0, (slack - between) / leading);
    var y = _edge + (slack - between - leading * restore) / 2;
    final rails = [for (final _ in roles) <double>[]];
    int? previous;
    for (final c in cells) {
      if (previous != null)
        y += previous == c.role ? _rowGap : _roleGap + between;
      final advance = c.em + (c.box.height - c.em) * restore;
      final ascent = c.box.height > 0
          ? -c.box.top * advance / c.box.height
          : 0.0;
      final baseline = c.box.height <= height
          ? (y + ascent).clamp(-c.box.top, height - c.box.bottom)
          : y + ascent;
      rails[c.role].add((baseline * env.$5).roundToDouble() / env.$5);
      y +=
          advance +
          guideSpace(c.role, mask) * fraction +
          guideLeading(c.role) * restore;
      previous = c.role;
    }
    if ((eligible & 1) != 0 &&
        rails.first.length == 1 &&
        (roles.first.spec.maxLines ?? 1) > 1) {
      final first = cells.first;
      final limit = rails.length > 1
          ? rails[1].first + cells.last.box.top - _roleGap
          : height - _edge;
      final lastBaseline =
          ((limit - first.box.bottom) * env.$5).floor() / env.$5;
      if (lastBaseline > rails.first.first) rails.first.add(lastBaseline);
    }
    return rails;
  }

  _Frame pending() => (
    mainGuides: false,
    subGuides: false,
    placements: [
      for (var i = 0; i < roles.length; i++)
        for (var j = 0; j < roles[i].plain.rows.length; j++)
          (role: i, row: j, guide: false, y: _rails[i][j]),
    ],
  );

  Future<_Frame?> resolve(bool Function() current) async {
    final ink = <_Band, Rect?>{};
    final bands = [
      for (final role in roles)
        for (final shape in [role.plain, if (role.hasGuides) role.annotated!])
          for (final row in shape.rows) ...[
            row.base,
            if (row.guide != null) row.guide!,
          ],
    ];
    await _measureBands(bands, env.$5, ink, current);
    if (!current()) return null;
    final main = roles.first.hasGuides;
    final sub = roles.length > 1 && roles.last.hasGuides;
    if (main && sub) {
      final both = _fit(ink, true, true);
      if (both != null) return both;
    }
    if (sub) {
      final secondary = _fit(ink, false, true);
      if (secondary != null) return secondary;
    }
    if (main) {
      final primary = _fit(ink, true, false);
      if (primary != null) return primary;
    }
    return pending();
  }

  _Frame? _fit(Map<_Band, Rect?> ink, bool main, bool sub) {
    final placements = <_Placement>[];
    var limit = env.$1.height - _edge;
    for (var i = roles.length - 1; i >= 0; i--) {
      final rows = roles[i].shape(i == 0 ? main : sub).rows;
      if (rows.length > _rails[i].length) return null;
      for (var j = rows.length - 1; j >= 0; j--) {
        final row = rows[j];
        final base = ink[row.base];
        if (base == null) return null;
        final dy = _rails[i][j];
        final extent = base.isEmpty ? row.base.envelope : base;
        final top = dy + extent.top, bottom = dy + extent.bottom;
        if (top < _edge || bottom > limit) return null;
        placements.add((role: i, row: j, guide: false, y: dy));
        if (row.guide case final band?) {
          final guide = ink[band];
          if (guide == null || guide.isEmpty) return null;
          final first = ((bottom + _rowGap - guide.top) * env.$5).ceil();
          final last = ((limit - guide.bottom) * env.$5).floor();
          if (last < first) return null;
          final preferred =
              ((bottom +
                          math.max(_rowGap, roles[i].guideEm(env) * 0.2) -
                          guide.top) *
                      env.$5)
                  .round();
          placements.add((
            role: i,
            row: j,
            guide: true,
            y: preferred.clamp(first, last) / env.$5,
          ));
        }
        limit = top - (j == 0 ? _roleGap : _rowGap);
      }
    }
    return (mainGuides: main, subGuides: sub, placements: placements);
  }
}

class _Sample {
  _Sample(this.band, double ratio) {
    final rect = band.envelope.inflate(math.max(8.0, band.envelope.height));
    left = (rect.left * ratio).floor();
    top = (rect.top * ratio).floor();
    width = (rect.right * ratio).ceil() - left;
    height = (rect.bottom * ratio).ceil() - top;
    guard = math.max(
      1,
      (math.max(8.0, band.envelope.height) * ratio / 4).ceil(),
    );
  }
  final _Band band;
  late final int left, top, width, height, guard;
}

Future<void> _measureBands(
  List<_Band> bands,
  double ratio,
  Map<_Band, Rect?> ink,
  bool Function() current,
) async {
  const maxPixels = 2 * 1024 * 1024;
  final samples = [for (final band in bands) _Sample(band, ratio)];
  var index = 0;
  while (index < samples.length && current()) {
    var width = 0, height = 0;
    final start = index;
    while (index < samples.length) {
      final s = samples[index];
      final w = math.max(width, s.width), h = height + s.height;
      if (w > 8192 || h > 8192 || w * h > maxPixels) break;
      width = w;
      height = h;
      index++;
    }
    if (start == index) {
      index++;
      continue;
    }
    final recorder = ui.PictureRecorder();
    final canvas = Canvas(recorder);
    var y = 0;
    for (var i = start; i < index; i++) {
      final s = samples[i];
      canvas.save();
      canvas.clipRect(
        Rect.fromLTWH(0, y.toDouble(), s.width.toDouble(), s.height.toDouble()),
      );
      canvas.translate(-s.left.toDouble(), (y - s.top).toDouble());
      canvas.scale(ratio);
      s.band.paint(canvas, Offset.zero);
      canvas.restore();
      y += s.height;
    }
    final picture = recorder.endRecording();
    final ui.Image image;
    try {
      image = picture.toImageSync(width, height);
    } on Exception {
      return;
    } finally {
      picture.dispose();
    }
    ByteData? bytes;
    try {
      bytes = await image.toByteData(format: ui.ImageByteFormat.rawRgba);
    } on Exception {
      return;
    } finally {
      image.dispose();
    }
    if (bytes == null || !current()) return;
    final pixels = bytes.buffer.asUint32List(
      bytes.offsetInBytes,
      bytes.lengthInBytes ~/ 4,
    );
    y = 0;
    for (var i = start; i < index; i++) {
      final s = samples[i];
      var l = s.width, t = s.height, r = -1, b = -1;
      for (var row = 0; row < s.height; row++) {
        final offset = (y + row) * width;
        var x = 0;
        while (x < s.width && pixels[offset + x] == 0) {
          x++;
        }
        if (x == s.width) continue;
        l = math.min(l, x);
        t = math.min(t, row);
        b = row;
        x = s.width - 1;
        while (pixels[offset + x] == 0) {
          x--;
        }
        r = math.max(r, x);
      }
      if (r < 0) {
        ink[s.band] = Rect.zero;
      } else if (l >= s.guard &&
          t >= s.guard &&
          r < s.width - s.guard &&
          b < s.height - s.guard) {
        ink[s.band] = Rect.fromLTRB(
          (s.left + l) / ratio,
          (s.top + t) / ratio,
          (s.left + r + 1) / ratio,
          (s.top + b + 1) / ratio,
        );
      }
      y += s.height;
    }
  }
}
