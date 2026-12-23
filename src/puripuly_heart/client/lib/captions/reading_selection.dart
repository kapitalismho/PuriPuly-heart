part of 'reading_text.dart';

extension _SourceGeometry on ReadingLayout {
  double _bottom(int i) => i + 1 == lines.length
      ? paragraph.height
      : lines[i + 1].baseline - lines[i + 1].ascent;
  int _line(double y, {bool withBands = false}) {
    for (var i = 0; i < lines.length - 1; i++) {
      if (y < _bottom(i) + (withBands ? (i + 1) * band : 0)) return i;
    }
    return lines.length - 1;
  }

  int _original(int display) {
    if (_visibleEnd case final end?) display = math.min(display, end);
    var delta = 0;
    for (final p in pairs) {
      if (display <= p.display) break;
      if (display < p.display + _Pair.displayLength) {
        return display == p.display + 1 ? p.source : p.source + p.length;
      }
      delta += p.length - _Pair.displayLength;
    }
    return (display + delta).clamp(0, source.length);
  }

  int _display(int original) {
    if (_visibleEnd case final end?) {
      if (original >= _original(end)) return end;
    }
    var delta = 0;
    for (final p in pairs) {
      if (original <= p.source) break;
      if (original < p.source + p.length) return p.display + 1;
      delta += p.length - _Pair.displayLength;
    }
    return original - delta;
  }

  Offset _origin(_Pair p, Rect rect) => Offset(
    rect.center.dx - p.base.width / 2,
    rect.top + _line(rect.center.dy) * band,
  );
  int hit(Offset local) {
    final i = _line(local.dy, withBands: true);
    final boxes = paragraph.inlinePlaceholderBoxes!;
    for (var n = 0; n < boxes.length; n++) {
      final rect = boxes[n].toRect();
      if (!rect.isEmpty &&
          _line(rect.center.dy) == i &&
          local.dx >= rect.left &&
          local.dx <= rect.right) {
        final p = pairs[n];
        return p.source +
            p.base
                .getPositionForOffset(
                  Offset(local.dx - _origin(p, rect).dx, p.base.height / 2),
                )
                .offset;
      }
    }
    return _original(
      paragraph
          .getPositionForOffset(
            Offset(
              local.dx,
              (i == 0 ? 0 : _bottom(i - 1)) / 2 + _bottom(i) / 2,
            ),
          )
          .offset,
    );
  }

  (Offset, double) caret(int offset) {
    final boxes = paragraph.inlinePlaceholderBoxes!;
    for (var i = 0; i < boxes.length; i++) {
      final p = pairs[i];
      final rect = boxes[i].toRect();
      if (!rect.isEmpty &&
          offset >= p.source &&
          offset <= p.source + p.length) {
        final pos = p.base.getOffsetForCaret(
          TextPosition(offset: offset - p.source),
          Rect.zero,
        );
        return (
          pos + _origin(p, rect) + Offset(0, p.base.height),
          p.base.height,
        );
      }
    }
    final pos = paragraph.getOffsetForCaret(
      TextPosition(offset: _display(offset)),
      Rect.zero,
    );
    final i = _line(pos.dy + 0.5);
    return (Offset(pos.dx, _bottom(i) + i * band), lines[i].height);
  }

  List<Rect> highlights(int start, int end) {
    final rects = <Rect>[];
    final boxes = paragraph.inlinePlaceholderBoxes!;
    void plain(int lo, int hi) {
      lo = math.max(start, lo);
      hi = math.min(end, hi);
      if (lo >= hi) return;
      for (final b in paragraph.getBoxesForSelection(
        TextSelection(baseOffset: _display(lo), extentOffset: _display(hi)),
      )) {
        final r = b.toRect();
        rects.add(r.shift(Offset(0, _line(r.center.dy) * band)));
      }
    }

    var last = 0;
    for (var i = 0; i < pairs.length; i++) {
      final p = pairs[i];
      plain(last, p.source);
      last = p.source + p.length;
      if (i >= boxes.length || end <= p.source || start >= last) continue;
      final rect = boxes[i].toRect();
      if (rect.isEmpty) continue;
      for (final b in p.base.getBoxesForSelection(
        TextSelection(
          baseOffset: math.max(0, start - p.source),
          extentOffset: math.min(p.length, end - p.source),
        ),
      )) {
        rects.add(b.toRect().shift(_origin(p, rect)));
      }
    }
    plain(last, source.length);
    return rects;
  }

  TextRange lineRange(int offset) {
    final r = paragraph.getLineBoundary(TextPosition(offset: _display(offset)));
    return TextRange(start: _original(r.start), end: _original(r.end));
  }
}

class _SelectableCaption extends LeafRenderObjectWidget {
  const _SelectableCaption({
    required this.layout,
    required this.registrar,
    required this.color,
  });
  final ReadingLayout layout;
  final SelectionRegistrar registrar;
  final Color color;
  @override
  _CaptionBox createRenderObject(BuildContext context) =>
      _CaptionBox(layout, color)..registrar = registrar;
  @override
  void updateRenderObject(BuildContext context, _CaptionBox box) {
    box.update(layout, color);
    box.registrar = registrar;
  }
}

class _SelectionChanges extends ChangeNotifier {
  void changed() => notifyListeners();
}

class _CaptionBox extends RenderBox with Selectable, SelectionRegistrant {
  _CaptionBox(this._layout, this._color);
  ReadingLayout _layout;
  Color _color;
  int? _base, _extent;
  LayerLink? _startHandle, _endHandle;
  TextPainter? _words;
  final _change = _SelectionChanges();
  void update(ReadingLayout layout, Color color) {
    if (_layout != layout) {
      if (_layout.source != layout.source) {
        _base = _extent = null;
        _words?.dispose();
        _words = null;
      }
      _layout = layout;
      markNeedsLayout();
      markNeedsSemanticsUpdate();
      _change.changed();
    }
    if (_color != color) {
      _color = color;
      markNeedsPaint();
    }
  }

  @override
  void addListener(VoidCallback cb) => _change.addListener(cb);
  @override
  void removeListener(VoidCallback cb) => _change.removeListener(cb);
  @override
  int get contentLength => _layout.source.length;
  @override
  List<Rect> get boundingBoxes => [Offset.zero & size];
  @override
  SelectedContentRange? getSelection() => _base == null
      ? null
      : SelectedContentRange(startOffset: _base!, endOffset: _extent!);
  @override
  SelectedContent? getSelectedContent() => _base == null
      ? null
      : SelectedContent(
          plainText: _layout.source.substring(
            math.min(_base!, _extent!),
            math.max(_base!, _extent!),
          ),
        );
  @override
  SelectionGeometry get value {
    if (_base == null || contentLength == 0) {
      return SelectionGeometry(
        status: SelectionStatus.none,
        hasContent: contentLength > 0,
      );
    }
    final forward = _base! <= _extent!;
    SelectionPoint point(int offset, bool left) {
      final (pos, h) = _layout.caret(offset);
      return SelectionPoint(
        localPosition: pos,
        lineHeight: h,
        handleType: _base == _extent
            ? TextSelectionHandleType.collapsed
            : left
            ? TextSelectionHandleType.left
            : TextSelectionHandleType.right,
      );
    }

    return SelectionGeometry(
      status: _base == _extent
          ? SelectionStatus.collapsed
          : SelectionStatus.uncollapsed,
      hasContent: true,
      startSelectionPoint: point(_base!, forward),
      endSelectionPoint: point(_extent!, !forward),
      selectionRects: _layout.highlights(
        math.min(_base!, _extent!),
        math.max(_base!, _extent!),
      ),
    );
  }

  TextRange _boundary(int offset, TextGranularity granularity) {
    final i = offset.clamp(0, contentLength - 1);
    return switch (granularity) {
      TextGranularity.character => CharacterBoundary(
        _layout.source,
      ).getTextBoundaryAt(i),
      TextGranularity.word => (_words ??= (TextPainter(
        text: TextSpan(text: _layout.source),
        textDirection: _layout.paragraph.textDirection,
      )..layout())).getWordBoundary(TextPosition(offset: i)),
      TextGranularity.line => _layout.lineRange(i),
      TextGranularity.paragraph => ParagraphBoundary(
        _layout.source,
      ).getTextBoundaryAt(i),
      TextGranularity.document => TextRange(start: 0, end: contentLength),
    };
  }

  void _edge(bool end, int offset) {
    if (end) {
      _extent = offset;
      _base ??= offset;
    } else {
      _base = offset;
      _extent ??= offset;
    }
  }

  @override
  SelectionResult dispatchSelectionEvent(SelectionEvent event) {
    var result = SelectionResult.none;
    if (contentLength == 0) return result;
    switch (event) {
      case ClearSelectionEvent():
        _base = _extent = null;
      case SelectAllSelectionEvent():
        _base = 0;
        _extent = contentLength;
      case SelectWordSelectionEvent() || SelectParagraphSelectionEvent():
        final word = event is SelectWordSelectionEvent;
        final pos = globalToLocal(
          word
              ? event.globalPosition
              : (event as SelectParagraphSelectionEvent).globalPosition,
        );
        final range = _boundary(
          _layout.hit(pos),
          word ? TextGranularity.word : TextGranularity.paragraph,
        );
        _base = range.start;
        _extent = range.end;
      case SelectionEdgeUpdateEvent():
        final end = event.type == SelectionEventType.endEdgeUpdate;
        final rect = Offset.zero & size;
        final pos = globalToLocal(event.globalPosition);
        result = SelectionUtils.getResultBasedOnRect(rect, pos);
        var index = result == SelectionResult.previous
            ? 0
            : result == SelectionResult.next
            ? contentLength
            : _layout.hit(pos);
        if (event.granularity != TextGranularity.character) {
          final range = _boundary(index, event.granularity);
          final anchor = end ? _base : _extent;
          index = index < (anchor ?? index) || (anchor == null && !end)
              ? range.start
              : range.end;
        }
        _edge(end, index);
      case GranularlyExtendSelectionEvent():
        final index =
            (event.isEnd ? _extent : _base) ??
            (event.forward ? 0 : contentLength);
        final beyond = event.forward ? index == contentLength : index == 0;
        final r = _boundary(
          event.forward ? index : index - 1,
          event.granularity,
        );
        _edge(event.isEnd, event.forward ? r.end : r.start);
        result = beyond
            ? (event.forward ? SelectionResult.next : SelectionResult.previous)
            : SelectionResult.end;
      case DirectionallyExtendSelectionEvent():
        final previous =
            event.direction == SelectionExtendDirection.previousLine ||
            event.direction == SelectionExtendDirection.backward;
        final (point, _) = _layout.caret(
          (event.isEnd ? _extent : _base) ?? (previous ? contentLength : 0),
        );
        final line = _layout._line(point.dy - 0.5, withBands: true);
        final target = switch (event.direction) {
          SelectionExtendDirection.previousLine => line - 1,
          SelectionExtendDirection.nextLine => line + 1,
          _ => line,
        };
        if (target < 0 || target >= _layout.lines.length) {
          result = previous ? SelectionResult.previous : SelectionResult.next;
          _edge(event.isEnd, previous ? 0 : contentLength);
        } else {
          final x = globalToLocal(Offset(event.dx, 0)).dx;
          _edge(
            event.isEnd,
            _layout.hit(
              Offset(x, _layout.lines[target].baseline + target * _layout.band),
            ),
          );
          result = SelectionResult.end;
        }
    }
    _change.changed();
    markNeedsPaint();
    return result;
  }

  @override
  void pushHandleLayers(LayerLink? startHandle, LayerLink? endHandle) {
    if (!attached) return; // The registrar also clears handles after removal.
    _startHandle = startHandle;
    _endHandle = endHandle;
    markNeedsPaint();
  }

  @override
  bool get alwaysNeedsCompositing => true;
  @override
  bool hitTestSelf(Offset position) => true;
  @override
  void performLayout() {
    size = constraints.constrain(_layout.size);
  }

  @override
  void describeSemanticsConfiguration(SemanticsConfiguration config) {
    super.describeSemanticsConfiguration(config);
    config.label = _layout.source;
    config.textDirection = _layout.paragraph.textDirection;
  }

  @override
  void paint(PaintingContext context, Offset offset) {
    final canvas = context.canvas;
    canvas.save();
    canvas.translate(offset.dx, offset.dy);
    if (_base != null) {
      final fill = Paint()..color = _color;
      for (final rect in value.selectionRects) {
        canvas.drawRect(rect, fill);
      }
    }
    _layout.paint(canvas, size);
    canvas.restore();
    if (_base == null || (_startHandle == null && _endHandle == null)) return;
    final geometry = value;
    void handle(LayerLink? link, SelectionPoint? p) {
      if (link != null && p != null) {
        context.pushLayer(
          LeaderLayer(link: link, offset: offset + p.localPosition),
          (context, offset) {},
          Offset.zero,
        );
      }
    }

    handle(_startHandle, geometry.startSelectionPoint);
    handle(_endHandle, geometry.endSelectionPoint);
  }

  @override
  void dispose() {
    registrar = null;
    _words?.dispose();
    _change.dispose();
    super.dispose();
  }
}
