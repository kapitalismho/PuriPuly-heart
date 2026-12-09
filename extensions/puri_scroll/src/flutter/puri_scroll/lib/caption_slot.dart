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
  final ReadingParagraph spec;
  final double band;
  final _Shape plain;
  final _Shape? annotated;
  bool get hasGuides => annotated?.hasGuides ?? false;
  bool get waiting => band > 0 && spec.runs.isEmpty;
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
    base = _Band(
      Rect.fromLTWH(
        line?.left ?? 0,
        0,
        line?.width ?? 0,
        line == null
            ? layout.paragraph.preferredLineHeight
            : layout.paragraph.height,
      ),
      (canvas, offset) {
        layout.paragraph.paint(canvas, offset);
        for (final (pair, box) in pairs) {
          pair.base.paint(
            canvas,
            offset + Offset(box.center.dx - pair.base.width / 2, box.top),
          );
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
  bool get hasGuides => roles.any((r) => r.hasGuides);
  void dispose() {
    for (final role in roles) {
      role.dispose();
    }
  }

  _Frame pending() {
    final height = env.$1.height;
    final roleGap = roles.length == 2 ? math.max(3.0, height * 0.085) : 0.0;
    var base = 0.0, reserve = 0.0;
    for (final role in roles) {
      for (final row in role.plain.rows) {
        base += row.base.envelope.height;
      }
      reserve += role.band * role.plain.rows.length;
    }
    final gap = math.min(roleGap, math.max(0.0, height - base));
    final bands = reserve == 0
        ? 0.0
        : ((height - base - gap - 4) / reserve).clamp(0.0, 1.0);
    var y = math.max(0.0, (height - base - gap - reserve * bands) / 2);
    final places = <_Placement>[];
    for (var i = 0; i < roles.length; i++) {
      if (i > 0) y += gap;
      final role = roles[i];
      for (var j = 0; j < role.plain.rows.length; j++) {
        places.add((role: i, row: j, guide: false, y: y));
        y += role.plain.rows[j].base.envelope.height + role.band * bands;
      }
    }
    return (mainGuides: false, subGuides: false, placements: places);
  }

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
    final tried = <(bool, bool)>{};
    for (final choice in const [(true, true), (false, true), (true, false)]) {
      final main = choice.$1 && (roles.first.hasGuides || roles.first.waiting);
      final sub =
          choice.$2 &&
          roles.length > 1 &&
          (roles.last.hasGuides || roles.last.waiting);
      if (!tried.add((main, sub)) ||
          !(main && roles.first.hasGuides || sub && roles.last.hasGuides))
        continue;
      final frame = _pack(ink, main, sub);
      if (frame != null) return frame;
    }
    return pending();
  }

  _Frame? _pack(Map<_Band, Rect?> ink, bool main, bool sub) {
    final entries =
        <
          ({
            int role,
            int row,
            bool guide,
            double top,
            double height,
            double gap,
          })
        >[];
    var total = 4.0;
    for (var i = 0; i < roles.length; i++) {
      final role = roles[i];
      final guided = i == 0 ? main : sub;
      final rows = role.shape(guided).rows;
      for (var j = 0; j < rows.length; j++) {
        final row = rows[j];
        for (final label in [false, true]) {
          final band = label ? row.guide : row.base;
          if (band == null) {
            if (guided && role.waiting) total += 2 + role.band;
            continue;
          }
          final rect = ink[band];
          if (rect == null || (label && rect.isEmpty)) return null;
          final h = rect.isEmpty ? band.envelope.height : rect.height;
          final gap = entries.isEmpty
              ? 0.0
              : !label && j == 0
              ? 3.0
              : 2.0;
          entries.add((
            role: i,
            row: j,
            guide: label,
            top: rect.top,
            height: h,
            gap: gap,
          ));
          total += h + gap;
        }
      }
    }
    final slack = env.$1.height - total;
    if (slack < 0) return null;
    final roleExtra = roles.length > 1
        ? math.min(slack, env.$1.height * 0.085)
        : 0.0;
    final interior = entries.where((e) => e.guide || e.row > 0).length;
    final rowExtra = interior == 0
        ? 0.0
        : math.min((slack - roleExtra) / interior, env.$1.height * 0.025);
    var y = 2 + (slack - roleExtra - rowExtra * interior) / 2;
    final placements = <_Placement>[];
    for (final e in entries) {
      y += e.gap;
      if (e.role == 1 && !e.guide && e.row == 0) y += roleExtra;
      if (e.guide || e.row > 0) y += rowExtra;
      final origin = ((y - e.top) * env.$5).round() / env.$5;
      placements.add((role: e.role, row: e.row, guide: e.guide, y: origin));
      y += e.height;
      if (!e.guide && roles[e.role].waiting && (e.role == 0 ? main : sub))
        y += 2 + roles[e.role].band;
    }
    return (
      mainGuides: main && roles.first.hasGuides,
      subGuides: sub && roles.last.hasGuides,
      placements: placements,
    );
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
