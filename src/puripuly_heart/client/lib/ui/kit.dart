import 'dart:math' as math;

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import 'covered.dart';
import 'enter.dart';
import 'entry_menu.dart';
import 'fit_text.dart';
import 'icons.dart';
import 'press.dart';
import 'rise.dart';
import 'slab.dart';
import 'tokens.dart';

class InSheet extends InheritedWidget {
  const InSheet({super.key, this.panel = false, required super.child});

  final bool panel;

  static bool of(BuildContext context) {
    final sheet = context.dependOnInheritedWidgetOfExactType<InSheet>();
    return sheet != null && !sheet.panel;
  }

  @override
  bool updateShouldNotify(InSheet oldWidget) => panel != oldWidget.panel;
}

enum KeySize {
  plain(9, 66, 26, 21),
  value(12, 116, 40, 21),
  sub(7, 58, 24, 21),
  middle(9, 80, 30, 21),
  narrow(12, 112, 34, 18);

  const KeySize(this.depth, this.height, this.text, this.note);

  final double depth;
  final double height;
  final double text;
  final double note;
}

enum KeyTone { normal, go, hot, still, warn, tonal }

SlabKind keyKind(
  BuildContext context, {
  required double depth,
  KeyTone tone = KeyTone.normal,
  bool strong = false,
  bool calm = false,
  double radius = 18,
}) {
  final tones = Tones.of(context);
  final sheet = InSheet.of(context);
  final clear = tones.surface.withValues(alpha: 0);
  final (face, edge, ink, hover) = switch (tone) {
    KeyTone.still => (clear, clear, tones.label, tones.label),
    KeyTone.hot => (
      tones.primary,
      tones.primaryEdge,
      tones.onPrimary,
      tones.onPrimary,
    ),
    KeyTone.warn => (tones.warn, tones.warnEdge, tones.onWarn, tones.onWarn),
    KeyTone.go => (tones.face, tones.container, tones.primary, tones.primary),
    KeyTone.tonal => (tones.tonal, tones.edge, tones.on, tones.primary),
    KeyTone.normal => (
      sheet ? tones.surface : tones.face,
      tones.container,
      strong ? tones.on : tones.label,
      tones.primary,
    ),
  };
  return SlabKind(
    depth: tone == KeyTone.still ? 0 : depth,
    radius: radius,
    face: face,
    edge: edge,
    ink: ink,
    hoverInk: calm ? ink : hover,
    onFace: tones.primary,
    onEdge: tones.primaryEdge,
    onInk: tones.onPrimary,
    hoverLift: tone == KeyTone.still ? 0 : 1,
  );
}

class KeyCap extends StatelessWidget {
  const KeyCap(
    this.label, {
    super.key,
    this.size = KeySize.plain,
    this.note = '',
    this.trailing,
    this.on = false,
    this.tone = KeyTone.normal,
    this.onTap,
    this.onSecondaryTap,
    this.height,
    this.width,
    this.textSize,
    this.enabled = true,
    this.held = false,
    this.depth,
    this.onBlocked,
    this.strong,
    this.margin = 14,
    this.lines = 2,
    this.noteLines = 1,
    this.rise,
  });

  final String label;
  final KeySize size;
  final String note;
  final Widget? trailing;
  final bool on;
  final KeyTone tone;
  final VoidCallback? onTap;
  final VoidCallback? onSecondaryTap;
  final double? height;
  final double? width;
  final double? textSize;
  final bool enabled;
  final bool held;
  final double? depth;
  final VoidCallback? onBlocked;
  final bool? strong;
  final double margin;
  final int lines;
  final int noteLines;
  final Duration? rise;

  @override
  Widget build(BuildContext context) {
    final strong =
        this.strong ??
        size == KeySize.value ||
            size == KeySize.middle ||
            size == KeySize.narrow;
    final words = FitText(
      label,
      size: textSize ?? size.text,
      lines: lines,
      align: TextAlign.center,
      height: 1.12,
    );
    final text = rise == null
        ? words
        : Rise(
            key: ValueKey(label),
            by: .35 * (textSize ?? size.text),
            duration: const Duration(milliseconds: 200),
            delay: rise!,
            curve: Curve$.cubic,
            child: words,
          );
    final key = Slab(
      kind: keyKind(
        context,
        depth: depth ?? size.depth,
        tone: tone,
        strong: strong,
        calm: size == KeySize.middle,
      ),
      on: on,
      held: held,
      width: width ?? double.infinity,
      height: height ?? size.height,
      onTap: !enabled ? onBlocked : (tone == KeyTone.still ? null : onTap),
      onSecondaryTap: onSecondaryTap,
      label: note.isEmpty ? label : '$label, $note',
      child: Padding(
        padding: EdgeInsets.symmetric(
          horizontal: margin,
          vertical: note.isEmpty ? 9 : 6.5,
        ),
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          children: [
            Flexible(
              child: trailing == null
                  ? text
                  : Row(
                      mainAxisAlignment: MainAxisAlignment.center,
                      children: [
                        Flexible(child: text),
                        trailing!,
                      ],
                    ),
            ),
            if (note.isNotEmpty)
              Padding(
                padding: const EdgeInsets.only(top: 4),
                child: FitText(
                  note,
                  size: size.note,
                  lines: noteLines,
                  align: TextAlign.center,
                  opacity: .8,
                  height: 1.2,
                ),
              ),
          ],
        ),
      ),
    );
    return Enter(
      kind: EnterKind.key,
      child: enabled ? key : Opacity(opacity: .45, child: key),
    );
  }
}

class RoundKey extends StatelessWidget {
  const RoundKey(
    this.icon, {
    super.key,
    required this.onTap,
    this.size = 72,
    this.iconSize = 34,
    this.depth = 9,
    this.label,
  });

  final Drawn icon;
  final VoidCallback? onTap;
  final double size;
  final double iconSize;
  final double depth;
  final String? label;

  @override
  Widget build(BuildContext context) => Slab(
    kind: keyKind(context, depth: depth, radius: size / 2),
    width: size,
    height: size,
    onTap: onTap,
    label: label,
    child: Center(child: DrawnIcon(icon, size: iconSize)),
  );
}

SlabKind tileKind(
  BuildContext context, {
  bool warn = false,
  bool hovers = true,
  double depth = 16,
  Color? ink,
}) {
  final tones = Tones.of(context);
  final rest = ink ?? (warn ? tones.onWarn : tones.label);
  return SlabKind(
    depth: depth,
    radius: panelRadius,
    face: warn ? tones.warn : tones.tonal,
    edge: warn ? tones.warnEdge : tones.edge,
    ink: rest,
    hoverInk: !hovers
        ? rest
        : warn
        ? tones.onWarn
        : tones.primary,
    onFace: warn ? tones.warn : tones.active,
    onEdge: warn ? tones.warnEdge : tones.activeEdge,
    onInk: warn ? tones.onWarn : tones.onActive,
    sink: .62,
    hoverSink: .54,
    hoverLift: hovers ? 2 : 0,
  );
}

class TileFace extends StatelessWidget {
  const TileFace({
    super.key,
    required this.icon,
    required this.label,
    this.size = 32,
    this.gap = 10,
    this.padding = 12,
    this.lines = 1,
    this.labelHeight,
    this.lineHeight,
  });

  final Widget icon;
  final String label;
  final double size;
  final double gap;
  final double padding;
  final int lines;
  final double? labelHeight;
  final double? lineHeight;

  @override
  Widget build(BuildContext context) {
    final text = FitText(
      label,
      size: size,
      lines: lines,
      height: lineHeight,
      align: TextAlign.center,
    );
    return Padding(
      padding: EdgeInsets.symmetric(horizontal: padding),
      child: Column(
        mainAxisAlignment: MainAxisAlignment.center,
        children: [
          icon,
          SizedBox(height: gap),
          labelHeight == null
              ? text
              : SizedBox(
                  height: labelHeight,
                  child: Center(child: text),
                ),
        ],
      ),
    );
  }
}

class Ring extends StatefulWidget {
  const Ring({
    super.key,
    this.size = 64,
    this.stroke = 9,
    this.margin = 8,
    this.color,
  });

  final double size;
  final double stroke;
  final double margin;
  final Color? color;

  @override
  State<Ring> createState() => _RingState();
}

class _RingState extends State<Ring> with SingleTickerProviderStateMixin {
  late final _turn = EndlessMotion(
    vsync: this,
    duration: const Duration(milliseconds: 700),
  )..play();

  @override
  void dispose() {
    _turn.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => Padding(
    padding: EdgeInsets.all(widget.margin),
    child: CustomPaint(
      size: Size.square(widget.size),
      painter: _RingPainter(
        _turn,
        widget.color ?? Ink.of(context),
        widget.stroke,
      ),
    ),
  );
}

class _RingPainter extends CustomPainter {
  _RingPainter(this.turn, this.color, this.stroke) : super(repaint: turn);

  final Animation<double> turn;
  final Color color;
  final double stroke;

  @override
  void paint(Canvas canvas, Size size) {
    final area = (Offset.zero & size).deflate(stroke / 2);
    final paint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = stroke
      ..color = color.withValues(alpha: color.a * .35);
    canvas.drawArc(area, 0, math.pi * 2, false, paint);
    canvas.drawArc(
      area,
      turn.value * math.pi * 2 - math.pi * .75,
      math.pi / 2,
      false,
      paint..color = color,
    );
  }

  @override
  bool shouldRepaint(_RingPainter old) =>
      old.color != color || old.stroke != stroke;
}

class Mark extends StatefulWidget {
  const Mark({
    super.key,
    required this.child,
    this.on = true,
    this.slow = false,
    this.color,
    this.share = 1,
    this.inset = 12,
    this.animate = true,
  });

  final Widget child;
  final bool on;
  final bool slow;
  final Color? color;
  final double share;
  final double inset;
  final bool animate;

  @override
  State<Mark> createState() => _MarkState();
}

class _MarkState extends State<Mark> with SingleTickerProviderStateMixin {
  static const _delay = 150;

  late final _fill = AnimationController(vsync: this);

  int get _length => widget.slow ? 1300 : 420;

  @override
  void initState() {
    super.initState();
    if (widget.on) {
      widget.animate ? _start() : _fill.value = 1;
    }
  }

  @override
  void didUpdateWidget(Mark old) {
    super.didUpdateWidget(old);
    if (widget.on && !old.on) {
      _start();
    } else if (!widget.on && old.on) {
      _fill.value = 0;
    } else if (old.slow && !widget.slow && _fill.isAnimating) {
      _fill.animateTo(1, duration: const Duration(milliseconds: 160));
    }
  }

  void _start() {
    _fill.duration = Duration(milliseconds: _delay + _length);
    _fill.forward(from: 0);
  }

  @override
  void dispose() {
    _fill.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => CustomPaint(
    painter: _MarkPainter(
      fill: _fill,
      delay: _delay / (_delay + _length),
      color: widget.color ?? Tones.of(context).stroke,
      share: widget.share,
      inset: widget.inset,
    ),
    child: widget.child,
  );
}

class _MarkPainter extends CustomPainter {
  _MarkPainter({
    required this.fill,
    required this.delay,
    required this.color,
    required this.share,
    required this.inset,
  }) : super(repaint: fill);

  final Animation<double> fill;
  final double delay;
  final Color color;
  final double share;
  final double inset;

  @override
  void paint(Canvas canvas, Size size) {
    final progress = fill.isCompleted
        ? 1.0
        : Curve$.cubic.transform(
            ((fill.value - delay) / (1 - delay)).clamp(0, 1),
          );
    final width = (size.width + inset * 2) * progress * share;
    if (width <= 0) {
      return;
    }
    final full = Rect.fromLTWH(
      -inset,
      size.height * .52,
      width,
      size.height * .44,
    );
    canvas.drawRRect(
      RRect.fromRectAndRadius(full, const Radius.circular(10)),
      Paint()..color = color,
    );
  }

  @override
  bool shouldRepaint(_MarkPainter old) =>
      old.color != color || old.share != share || old.inset != inset;
}

class Well extends StatelessWidget {
  const Well({
    super.key,
    this.height,
    this.child,
    this.padding = const EdgeInsets.fromLTRB(26, 6, 26, 0),
    this.radius = 18,
    this.enabled = true,
    this.warn = false,
    this.lit = false,
  });

  final double? height;
  final Widget? child;
  final EdgeInsets padding;
  final double radius;
  final bool enabled;
  final bool warn;
  final bool lit;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    final well = CustomPaint(
      painter: warn
          ? _WellPainter(tones.warn, tones.warnEdge, radius)
          : _WellPainter(tones.well, tones.edge, radius),
      foregroundPainter: lit ? _RimPainter(tones.primary, radius) : null,
      child: SizedBox(
        height: height,
        child: Padding(
          padding: padding,
          child: Ink(color: tones.label, child: child ?? const SizedBox()),
        ),
      ),
    );
    return enabled
        ? well
        : IgnorePointer(child: Opacity(opacity: .45, child: well));
  }
}

class _RimPainter extends CustomPainter {
  const _RimPainter(this.color, this.radius);

  final Color color;
  final double radius;

  @override
  void paint(Canvas canvas, Size size) => canvas.drawRRect(
    RRect.fromRectAndRadius(
      (Offset.zero & size).deflate(1.5),
      Radius.circular(radius - 1.5),
    ),
    Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 3
      ..color = color,
  );

  @override
  bool shouldRepaint(_RimPainter old) =>
      old.color != color || old.radius != radius;
}

class _WellPainter extends CustomPainter {
  const _WellPainter(this.color, this.shadow, this.radius);

  final Color color;
  final Color shadow;
  final double radius;

  @override
  void paint(Canvas canvas, Size size) {
    final shape = RRect.fromRectAndRadius(
      Offset.zero & size,
      Radius.circular(radius),
    );
    canvas.drawRRect(shape, Paint()..color = shadow);
    canvas
      ..save()
      ..clipRRect(shape)
      ..drawRRect(
        RRect.fromLTRBR(
          0,
          7,
          size.width,
          size.height + 7,
          Radius.circular(radius),
        ),
        Paint()..color = color,
      )
      ..restore();
  }

  @override
  bool shouldRepaint(_WellPainter old) =>
      old.color != color || old.shadow != shadow || old.radius != radius;
}

class Entry extends StatelessWidget {
  const Entry({
    super.key,
    required this.controller,
    this.focusNode,
    this.size = 28,
    this.label,
    this.hint,
    this.hintSize,
    this.onSubmitted,
    this.onChanged,
    this.obscure = false,
    this.multiline = false,
    this.expands = false,
    this.maxLength,
    this.formatters,
    this.lineHeight,
    this.align = TextAlign.start,
    this.autofocus = false,
    this.readOnly = false,
    this.color,
    this.cursor,
  });

  final TextEditingController controller;
  final FocusNode? focusNode;
  final double size;
  final String? label;
  final String? hint;
  final double? hintSize;
  final ValueChanged<String>? onSubmitted;
  final ValueChanged<String>? onChanged;
  final bool obscure;
  final bool multiline;
  final bool expands;
  final int? maxLength;
  final List<TextInputFormatter>? formatters;
  final double? lineHeight;
  final TextAlign align;
  final bool autofocus;
  final bool readOnly;
  final Color? color;
  final Color? cursor;

  @override
  Widget build(BuildContext context) => _EntryField(entry: this);
}

class _EntryField extends StatefulWidget {
  const _EntryField({required this.entry});

  final Entry entry;

  @override
  State<_EntryField> createState() => _EntryFieldState();
}

class _EntryFieldState extends State<_EntryField>
    implements TextSelectionGestureDetectorBuilderDelegate {
  @override
  final editableTextKey = GlobalKey<EditableTextState>();
  FocusNode? _own;
  late final _gestures = TextSelectionGestureDetectorBuilder(delegate: this);
  final _scroll = ScrollController();
  final _undo = UndoHistoryController();

  FocusNode get _focus => widget.entry.focusNode ?? (_own ??= FocusNode());

  @override
  bool get forcePressEnabled => false;

  @override
  bool get selectionEnabled => true;

  @override
  void dispose() {
    _own?.dispose();
    _scroll.dispose();
    _undo.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final entry = widget.entry;
    final tones = Tones.of(context);
    final base = DefaultTextStyle.of(context).style;
    final style = base.copyWith(
      fontSize: entry.size,
      color: entry.color ?? tones.on,
      height: entry.lineHeight,
    );
    final strut = StrutStyle.fromTextStyle(style, forceStrutHeight: true);
    Widget field = RepaintBoundary(
      child: EditableText(
        key: editableTextKey,
        controller: entry.controller,
        focusNode: _focus,
        undoController: _undo,
        scrollController: _scroll,
        style: style,
        strutStyle: strut,
        cursorColor: entry.cursor ?? tones.primary,
        cursorWidth: 2.5,
        cursorRadius: const Radius.circular(2),
        backgroundCursorColor: tones.label,
        selectionColor: tones.stroke,
        selectionControls: desktopEntryControls,
        rendererIgnoresPointer: true,
        mouseCursor: SystemMouseCursors.text,
        obscureText: entry.obscure,
        obscuringCharacter: '•',
        autocorrect: false,
        enableSuggestions: false,
        maxLines: entry.expands ? null : (entry.multiline ? null : 1),
        minLines: entry.expands ? null : 1,
        expands: entry.expands,
        textAlign: entry.align,
        autofocus: entry.autofocus,
        readOnly: entry.readOnly,
        selectAllOnFocus: false,
        inputFormatters: [
          if (entry.maxLength case final length?)
            LengthLimitingTextInputFormatter(length),
          ...?entry.formatters,
        ],
        keyboardType: entry.multiline || entry.expands
            ? TextInputType.multiline
            : TextInputType.text,
        textInputAction: entry.multiline || entry.expands
            ? TextInputAction.newline
            : TextInputAction.done,
        onChanged: entry.onChanged,
        onEditingComplete: entry.multiline || entry.expands ? null : () {},
        onSubmitted: entry.onSubmitted,
        contextMenuBuilder: (menu, state) => EntryMenu(
          from: context,
          anchor: state.contextMenuAnchors.primaryAnchor,
          onClose: state.hideToolbar,
          items: [
            for (final item in state.contextMenuButtonItems)
              if (switch (item.type) {
                    ContextMenuButtonType.cut => MenuWord.cut,
                    ContextMenuButtonType.copy => MenuWord.copy,
                    ContextMenuButtonType.paste => MenuWord.paste,
                    ContextMenuButtonType.selectAll => MenuWord.selectAll,
                    _ => null,
                  }
                  case final word? when item.onPressed != null)
                (word, item.onPressed!),
          ],
        ),
        onTapOutside: (_) {},
      ),
    );
    if (entry.label ?? entry.hint case final label?) {
      field = MergeSemantics(
        child: Semantics(label: label, child: field),
      );
    }
    return MouseRegion(
      cursor: SystemMouseCursors.text,
      child: _gestures.buildGestureDetector(
        behavior: HitTestBehavior.translucent,
        child: entry.hint == null
            ? (entry.expands || entry.multiline
                  ? field
                  : Align(alignment: Alignment.centerLeft, child: field))
            : Stack(
                fit: entry.expands ? StackFit.expand : StackFit.loose,
                alignment: Alignment.centerLeft,
                children: [
                  ValueListenableBuilder(
                    valueListenable: entry.controller,
                    builder: (context, value, child) =>
                        Visibility(visible: value.text.isEmpty, child: child!),
                    child: ExcludeSemantics(
                      child: FitText(
                        entry.hint!,
                        size: entry.hintSize ?? entry.size,
                        color: tones.label,
                      ),
                    ),
                  ),
                  field,
                ],
              ),
      ),
    );
  }
}

class LabelField extends StatefulWidget {
  const LabelField({
    super.key,
    required this.label,
    required this.controller,
    this.focusNode,
    this.obscure = false,
    this.onSubmitted,
    this.onChanged,
    this.onLeft,
    this.stored,
    this.shown,
    this.trailing,
    this.maxLength,
    this.height = 108,
    this.multiline = false,
    this.enabled = true,
    this.formatters,
  });

  final String label;
  final TextEditingController controller;
  final FocusNode? focusNode;
  final bool obscure;
  final ValueChanged<String>? onSubmitted;
  final ValueChanged<String>? onChanged;
  final ValueChanged<String>? onLeft;
  final String? stored;
  final Widget? shown;
  final Widget? trailing;
  final int? maxLength;
  final double? height;
  final bool multiline;
  final bool enabled;
  final List<TextInputFormatter>? formatters;

  @override
  State<LabelField> createState() => _LabelFieldState();
}

class _LabelFieldState extends State<LabelField> {
  FocusNode? _own;

  FocusNode get _focus => widget.focusNode ?? (_own ??= FocusNode());

  @override
  void initState() {
    super.initState();
    _focus.addListener(_moved);
  }

  void _moved() {
    if (!_focus.hasFocus) {
      widget.onLeft?.call(widget.controller.text);
    }
    setState(() {});
  }

  @override
  void dispose() {
    _focus.removeListener(_moved);
    _own?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => Well(
    height: widget.height,
    enabled: widget.enabled,
    padding: EdgeInsets.zero,
    child: GestureDetector(
      behavior: HitTestBehavior.opaque,
      onTap: _focus.requestFocus,
      child: ValueListenableBuilder(
        valueListenable: widget.controller,
        builder: (context, value, entry) {
          final stored = widget.stored;
          final small =
              widget.multiline ||
              stored != null ||
              _focus.hasFocus ||
              value.text.isNotEmpty;
          final field = Stack(
            children: [
              AnimatedPositioned(
                duration: Time.hover,
                curve: Curve$.out,
                left: 30,
                right: 20,
                top: small ? 16 : 38,
                child: ExcludeSemantics(
                  child: TweenAnimationBuilder(
                    duration: Time.hover,
                    curve: Curve$.out,
                    tween: Tween(end: small ? 21.0 : 32.0),
                    builder: (context, size, _) => SizedBox(
                      height: size * 1.3,
                      child: Align(
                        alignment: Alignment.centerLeft,
                        child: FitText(
                          widget.label,
                          size: size,
                          height: 1.3,
                          color: Tones.of(context).label,
                        ),
                      ),
                    ),
                  ),
                ),
              ),
              if (stored != null && value.text.isEmpty)
                Positioned(
                  left: 30,
                  right: 20,
                  top: 46,
                  height: 46,
                  child: Align(
                    alignment: Alignment.centerLeft,
                    child: FitText(
                      stored,
                      size: 27,
                      lines: null,
                      height: 1.15,
                      color: Tones.of(context).on,
                    ),
                  ),
                ),
              Positioned(
                key: const ValueKey('entry'),
                left: 30,
                right: 20,
                top: 46,
                height: widget.multiline ? null : 46,
                bottom: widget.multiline ? 16 : null,
                child: Align(
                  alignment: widget.multiline
                      ? Alignment.topLeft
                      : Alignment.centerLeft,
                  child: entry,
                ),
              ),
              if (widget.shown case final shown? when value.text.isEmpty)
                Positioned(
                  left: 30,
                  right: 20,
                  top: 46,
                  height: 46,
                  child: Align(alignment: Alignment.centerLeft, child: shown),
                ),
            ],
          );
          return Row(
            crossAxisAlignment: widget.multiline
                ? CrossAxisAlignment.stretch
                : CrossAxisAlignment.center,
            children: [
              Expanded(
                child: widget.multiline
                    ? field
                    : SizedBox(height: widget.height, child: field),
              ),
              if (widget.trailing case final trailing?)
                Padding(
                  padding: const EdgeInsets.only(right: 26, top: 6),
                  child: widget.multiline ? Center(child: trailing) : trailing,
                ),
            ],
          );
        },
        child: Entry(
          label: widget.label,
          controller: widget.controller,
          focusNode: _focus,
          size: widget.multiline ? 23 : 27,
          lineHeight: widget.multiline ? 1.4 : null,
          obscure: widget.obscure,
          expands: widget.multiline,
          maxLength: widget.maxLength,
          onSubmitted: widget.onSubmitted,
          onChanged: widget.onChanged,
          formatters: widget.formatters,
        ),
      ),
    ),
  );
}

final desktopEntryControls = _EntryControls();

class _EntryControls extends TextSelectionControls
    with TextSelectionHandleControls {
  @override
  Widget buildHandle(
    BuildContext context,
    TextSelectionHandleType type,
    double textLineHeight, [
    VoidCallback? onTap,
  ]) => const SizedBox.shrink();

  @override
  Offset getHandleAnchor(TextSelectionHandleType type, double textLineHeight) =>
      Offset.zero;

  @override
  Size getHandleSize(double textLineHeight) => Size.zero;
}

class Duo extends StatelessWidget {
  const Duo({
    super.key,
    required this.first,
    required this.second,
    required this.value,
    required this.onChanged,
    this.onBlocked,
  });

  final String first;
  final String second;
  final bool value;
  final ValueChanged<bool>? onChanged;
  final VoidCallback? onBlocked;

  @override
  Widget build(BuildContext context) => onChanged == null
      ? Opacity(opacity: .45, child: _switch(context))
      : _switch(context);

  Widget _switch(BuildContext context) {
    final tones = Tones.of(context);
    return Pressable(
      radius: 20,
      onTap: onChanged == null ? onBlocked : () => onChanged!(!value),
      label: value ? second : first,
      builder: (context, hover, down) => CustomPaint(
        painter: _WellPainter(tones.well, tones.edge, 20),
        child: SizedBox(
          height: 66,
          child: Stack(
            clipBehavior: Clip.none,
            fit: StackFit.expand,
            children: [
              LayoutBuilder(
                builder: (context, box) {
                  final width = box.maxWidth / 2 - 10;
                  return Stack(
                    clipBehavior: Clip.none,
                    children: [
                      AnimatedPositioned(
                        duration: const Duration(milliseconds: 240),
                        curve: Curve$.back,
                        left: value ? 7 + width + 6 : 7,
                        top: 9,
                        width: width,
                        height: 48,
                        child: DecoratedBox(
                          decoration: BoxDecoration(
                            color: tones.primary,
                            borderRadius: BorderRadius.circular(14),
                            boxShadow: [
                              BoxShadow(
                                color: tones.primaryEdge,
                                offset: const Offset(0, 4),
                              ),
                            ],
                          ),
                        ),
                      ),
                    ],
                  );
                },
              ),
              Row(
                children: [
                  for (final (label, chosen) in [
                    (first, !value),
                    (second, value),
                  ])
                    Expanded(
                      child: Padding(
                        padding: const EdgeInsets.symmetric(horizontal: 16),
                        child: Center(
                          child: TweenAnimationBuilder(
                            duration: const Duration(milliseconds: 200),
                            tween: ColorTween(
                              end: chosen ? tones.onPrimary : tones.label,
                            ),
                            builder: (context, color, _) => FitText(
                              label,
                              size: 26,
                              height: 1.1,
                              color: color,
                              align: TextAlign.center,
                            ),
                          ),
                        ),
                      ),
                    ),
                ],
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class WordButton extends StatelessWidget {
  const WordButton({
    super.key,
    required this.onTap,
    required this.builder,
    this.ink,
    this.hoverInk,
    this.focusable = true,
    this.label,
  });

  final VoidCallback? onTap;
  final Widget Function(BuildContext context, bool hover, bool down) builder;
  final Color? ink;
  final Color? hoverInk;
  final bool focusable;
  final String? label;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    return Pressable(
      onTap: onTap,
      focusable: focusable,
      label: label,
      radius: 8,
      builder: (context, hover, down) => InkFade(
        color: hover && onTap != null
            ? hoverInk ?? tones.primary
            : ink ?? tones.label,
        child: Builder(builder: (context) => builder(context, hover, down)),
      ),
    );
  }
}

class InkFade extends StatelessWidget {
  const InkFade({super.key, required this.color, required this.child});

  final Color color;
  final Widget child;

  @override
  Widget build(BuildContext context) => TweenAnimationBuilder(
    duration: const Duration(milliseconds: 150),
    tween: ColorTween(end: color),
    child: child,
    builder: (context, value, child) => Ink(color: value!, child: child!),
  );
}

class FlatWord extends StatelessWidget {
  const FlatWord(
    this.label, {
    super.key,
    required this.onTap,
    this.size = 26,
    this.align = TextAlign.start,
    this.ink,
  });

  final String label;
  final VoidCallback? onTap;
  final double size;
  final TextAlign align;
  final Color? ink;

  @override
  Widget build(BuildContext context) => WordButton(
    onTap: onTap,
    ink: ink,
    hoverInk: ink?.withValues(alpha: 1),
    label: label,
    builder: (context, hover, down) => FitText(label, size: size, align: align),
  );
}
