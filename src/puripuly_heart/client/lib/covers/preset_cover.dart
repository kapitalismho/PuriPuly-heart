import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/choosing.dart';
import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../app/toasts.dart';
import '../core/catalog.dart';
import '../core/protocol.dart';
import '../screens/deck.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/press.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'engine_cover.dart';
import 'language_cover.dart';

String presetName(Catalog text, PresetSlot slot) =>
    slot.alias.isEmpty ? text('presets.slot', {'slot': slot.slot}) : slot.alias;

final class PresetCover extends CoverPage {
  PresetCover(this.slot);

  factory PresetCover.fresh(AppModel app, int slot) {
    final entry = app.slot(slot);
    if (entry != null && entry.values == null) {
      unawaited(app.createPreset(slot));
    }
    return PresetCover(slot);
  }

  final int slot;

  @override
  String get name => 'preset:$slot';

  @override
  Widget build(BuildContext context) => _PresetSheet(slot: slot);
}

class _PresetSheet extends StatefulWidget {
  const _PresetSheet({required this.slot});

  final int slot;

  @override
  State<_PresetSheet> createState() => _PresetSheetState();
}

class _PresetSheetState extends State<_PresetSheet> {
  late final AppModel _app = context.app;
  late final _choosing = _app.choosing(widget.slot) as PresetChoosing;
  Roll _roll = const Roll(0, Offset.zero);
  int? _opened;

  @override
  void initState() {
    super.initState();
    _opened = _app.slot(widget.slot)?.revision;
  }

  @override
  void dispose() {
    final entry = _app.slot(widget.slot);
    if (entry != null &&
        entry.revision != _opened &&
        entry.state == PresetSlotState.unavailable &&
        entry.reasons.isNotEmpty) {
      scheduleMicrotask(
        () => _app.say(
          'presets.saved_unavailable',
          tone: ToastTone.warn,
          values: {'reason': _app.text.message(entry.reasons.first)},
        ),
      );
    }
    super.dispose();
  }

  void _swap(int row) {
    setState(() => _roll = Roll(_roll.serial + 1, Offset.zero, swapped: row));
    unawaited(_choosing.swap(row));
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: _choosing,
    builder: (context, _) => _build(context),
  );

  Widget _build(BuildContext context) {
    final entry = _app.slot(widget.slot);
    if (entry == null) {
      return const SizedBox();
    }
    final tones = Tones.of(context);
    final sheet = Stack(
      fit: StackFit.expand,
      children: [
        Positioned(
          left: sheetLeft,
          right: 160,
          top: 38,
          child: Align(
            alignment: Alignment.topLeft,
            child: PresetNameField(slot: widget.slot, size: 40),
          ),
        ),
        if (entry.values != null)
          SheetBody(
            bottom: 40,
            child: Column(
              children: [
                Expanded(
                  child: Row(
                    children: [
                      Expanded(child: _side(0, 'recognition.self')),
                      const SizedBox(width: 32),
                      Expanded(child: _side(1, 'recognition.peer')),
                    ],
                  ),
                ),
                const SizedBox(height: 34),
                Row(
                  children: [
                    Glyph(Icons$.translate, size: 56, color: tones.label),
                    const SizedBox(width: 28),
                    Expanded(
                      child: _engine('translation.selection', height: 92),
                    ),
                  ],
                ),
              ],
            ),
          ),
      ],
    );
    return GestureDetector(
      behavior: HitTestBehavior.translucent,
      onTap: () => FocusManager.instance.primaryFocus?.unfocus(),
      child: sheet,
    );
  }

  Widget _engine(String field, {required double height}) {
    final text = _app.text;
    final option = _choosing.chosen(field);
    final (name, note) = option == null
        ? ('', '')
        : splitNote(text.option(option));
    return KeyCap(
      name,
      note: note,
      size: KeySize.value,
      height: height,
      textSize: 32,
      onTap: () => _app.nav.open(EngineCover(field, slot: widget.slot)),
    );
  }

  Widget _side(int row, String engine) {
    final text = _app.text;
    final tones = Tones.of(context);
    final second = _choosing.rule('languages.secondary_source');
    final cells = [
      for (final cell in Pairs.of((key) => _choosing[key]).cells)
        [for (final code in cell) shortLanguage(text, code)],
    ];
    return Enter(
      kind: EnterKind.item,
      child: DecoratedBox(
        decoration: BoxDecoration(
          color: tones.surface,
          borderRadius: BorderRadius.circular(panelRadius),
        ),
        child: Stack(
          children: [
            Positioned(
              left: 30,
              top: 24,
              child: Glyph(
                row == 0 ? Icons$.mic : Icons$.headset,
                size: 52,
                color: tones.label,
              ),
            ),
            Positioned(
              left: 16,
              right: 16,
              top: 76,
              bottom: 150,
              child: LayoutBuilder(
                builder: (context, box) {
                  final own = cells.sublist(row * 2, row * 2 + 2);
                  final pairs = cells.any((cell) => cell.length > 1);
                  final size = sharedSize(
                    context,
                    [
                      for (final cell in cells.take(2))
                        if (cell.length < 2) cell,
                    ],
                    sharedSize(context, cells, pairs ? 60 : 72, box.maxWidth),
                    box.maxWidth - LanguageCell.addRoom * 2,
                  );
                  Widget cell(int side) => Expanded(
                    child: LanguageCell(
                      words: own[side],
                      size: size,
                      roll: _roll,
                      order: side,
                      row: row,
                      side: side,
                      canAdd: row == 0,
                      refusal: side == 0 && !(second?.applies ?? false)
                          ? second?.reason
                          : null,
                      onTap: (word) => _app.nav.open(
                        LanguageCover(
                          languageFields[row * 2 + side][word],
                          slot: widget.slot,
                        ),
                      ),
                    ),
                  );
                  return Column(
                    children: [
                      cell(0),
                      SizedBox(
                        height: 52,
                        child: SwapKey(
                          width: 96,
                          size: 52,
                          down: true,
                          onTap: () => _swap(row),
                        ),
                      ),
                      cell(1),
                    ],
                  );
                },
              ),
            ),
            Positioned(
              left: 24,
              right: 24,
              bottom: 34,
              child: InSheet(panel: true, child: _engine(engine, height: 100)),
            ),
          ],
        ),
      ),
    );
  }
}

class PresetNameField extends StatefulWidget {
  const PresetNameField({super.key, required this.slot, required this.size});

  final int slot;
  final double size;

  @override
  State<PresetNameField> createState() => _PresetNameFieldState();
}

class _PresetNameFieldState extends State<PresetNameField> {
  final _text = TextEditingController();
  final _focus = FocusNode();
  late final AppModel _app = context.app;
  late final Where _view;
  String? _sent;

  PresetSlot? get _entry => _app.slot(widget.slot);

  @override
  void initState() {
    super.initState();
    _view = _app.nav.view;
    CoverScope.of(context).onEscape = _escape;
    _focus.addListener(_moved);
    _app.core.presets.addListener(_changed);
    _restore();
  }

  void _restore() {
    if (_entry case final entry?) {
      _text.text = presetName(_app.text, entry);
    }
  }

  void _changed() {
    if (!_focus.hasFocus && _sent == null) {
      _restore();
    }
  }

  bool _escape() {
    if (!_focus.hasFocus) {
      return false;
    }
    _restore();
    _focus.unfocus();
    return true;
  }

  void _moved() {
    if (_focus.hasFocus) {
      _text.selection = TextSelection(
        baseOffset: 0,
        extentOffset: _text.text.length,
      );
    } else if (_draft case final alias?) {
      unawaited(_save(alias));
    } else {
      _changed();
    }
    setState(() {});
  }

  String? get _draft {
    final typed = _text.text.trim();
    final standing = _app.text('presets.slot', {'slot': widget.slot});
    final alias = typed == standing ? '' : typed;
    final entry = _entry;
    return entry == null || alias == entry.alias || alias == _sent
        ? null
        : alias;
  }

  Future<void> _save(String alias) async {
    _sent = alias;
    await _app.recorded(
      () => _app.core.run(
        PresetsRenameCommand(
          slot: widget.slot,
          slotRevision: _entry!.revision,
          alias: alias,
        ),
      ),
      view: _view,
    );
    _sent = null;
    if (mounted) {
      _changed();
    }
  }

  @override
  void dispose() {
    if (_draft case final alias?) {
      scheduleMicrotask(() => unawaited(_save(alias)));
    }
    _focus.removeListener(_moved);
    _app.core.presets.removeListener(_changed);
    _text.dispose();
    _focus.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => GestureDetector(
    behavior: HitTestBehavior.opaque,
    onTap: _focus.requestFocus,
    child: Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Flexible(
          child: IntrinsicWidth(
            child: Entry(
              controller: _text,
              focusNode: _focus,
              size: widget.size,
              maxLength: 32,
              hint: _focus.hasFocus ? _app.text('presets.alias_hint') : null,
              onSubmitted: (_) => _focus.unfocus(),
            ),
          ),
        ),
        const SizedBox(width: 14),
        Opacity(
          opacity: .6,
          child: DrawnIcon(
            Drawn.pen,
            size: widget.size * .7,
            color: Tones.of(context).label,
          ),
        ),
      ],
    ),
  );
}

class LanguageCell extends StatefulWidget {
  const LanguageCell({
    super.key,
    required this.words,
    required this.size,
    required this.roll,
    required this.order,
    required this.row,
    required this.side,
    required this.canAdd,
    required this.refusal,
    required this.onTap,
  });

  static const addRoom = 64.0;

  final List<String> words;
  final double size;
  final Roll roll;
  final int order;
  final int row;
  final int side;
  final bool canAdd;
  final Message? refusal;
  final void Function(int index) onTap;

  @override
  State<LanguageCell> createState() => _LanguageCellState();
}

class _LanguageCellState extends State<LanguageCell>
    with SingleTickerProviderStateMixin {
  late final _motion = AnimationController(vsync: this, value: 1);
  List<String>? _old;
  Offset _way = Offset.zero;
  Offset _shift = Offset.zero;
  double _delay = 0;
  bool _hover = false;

  @override
  void didUpdateWidget(LanguageCell old) {
    super.didUpdateWidget(old);
    if (old.words.join('\n') == widget.words.join('\n')) {
      return;
    }
    final roll = widget.roll;
    final swapped = roll.swapped == widget.row;
    _way = swapped ? Offset.zero : roll.direction;
    _shift = swapped ? Offset(0, widget.side == 0 ? 12 : -12) : Offset.zero;
    _old = _way == Offset.zero ? null : old.words;
    _delay = _way == Offset.zero ? 0 : widget.order * 30;
    _motion
      ..duration = Duration(
        milliseconds: (_delay + (_way == Offset.zero ? 200 : 260)).round(),
      )
      ..forward(from: 0);
  }

  @override
  void dispose() {
    _motion.dispose();
    super.dispose();
  }

  double _part(double start, double length) =>
      ((_motion.value * _motion.duration!.inMilliseconds - start) / length)
          .clamp(0, 1);

  @override
  Widget build(BuildContext context) => MouseRegion(
    onEnter: (_) => setState(() => _hover = true),
    onExit: (_) => setState(() => _hover = false),
    child: ClipRect(
      child: LayoutBuilder(
        builder: (context, box) => AnimatedBuilder(
          animation: _motion,
          child: _words(widget.words, live: true),
          builder: (context, child) {
            if (!_motion.isAnimating) {
              return child!;
            }
            final way = Offset(
              _way.dx * box.maxWidth * .7 * widget.roll.far,
              _way.dy * box.maxHeight * widget.roll.far,
            );
            final rolls = _way != Offset.zero;
            final entering = Curve$.cubic.transform(
              _part(_delay + (rolls ? 60 : 0), 200),
            );
            final leaving = Curve$.out.transform(_part(_delay, 150));
            return Stack(
              fit: StackFit.expand,
              children: [
                if (_old case final old? when leaving < 1)
                  Opacity(
                    opacity: 1 - leaving,
                    child: Transform.translate(
                      offset: way * leaving,
                      child: _words(old, live: false),
                    ),
                  ),
                Opacity(
                  opacity: entering,
                  child: Transform.translate(
                    offset: (rolls ? -way : _shift) * (1 - entering),
                    child: child,
                  ),
                ),
              ],
            );
          },
        ),
      ),
    ),
  );

  Widget _words(List<String> words, {required bool live}) {
    final adds = live && widget.canAdd && words.length < 2;
    return Center(
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          if (adds) const SizedBox(width: LanguageCell.addRoom),
          Flexible(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                for (final (index, word) in words.indexed) ...[
                  if (index > 0) const SizedBox(height: 4),
                  _Word(
                    word,
                    size: widget.size,
                    onTap: live ? () => widget.onTap(index) : null,
                  ),
                ],
              ],
            ),
          ),
          if (adds) SizedBox(width: LanguageCell.addRoom, child: _add()),
        ],
      ),
    );
  }

  Widget _add() {
    final tones = Tones.of(context);
    final refusal = widget.refusal;
    return AnimatedOpacity(
      duration: const Duration(milliseconds: 150),
      curve: Curve$.out,
      opacity: _hover ? 1 : 0,
      child: AnimatedScale(
        duration: const Duration(milliseconds: 200),
        curve: Curve$.back,
        scale: _hover ? 1 : .84,
        child: Pressable(
          onTap: () =>
              refusal == null ? widget.onTap(1) : context.app.tell(refusal),
          radius: 12,
          builder: (context, hover, down) => AnimatedScale(
            duration: const Duration(milliseconds: 100),
            scale: down && refusal == null ? .96 : 1,
            child: InkFade(
              color: refusal != null
                  ? tones.on.withValues(alpha: .35)
                  : hover
                  ? tones.primary
                  : tones.label,
              child: Padding(
                padding: const EdgeInsets.symmetric(
                  horizontal: 10,
                  vertical: 6,
                ),
                child: Glyph(Icons$.add, size: 44),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

class _Word extends StatelessWidget {
  const _Word(this.word, {required this.size, required this.onTap});

  final String word;
  final double size;
  final VoidCallback? onTap;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    final ink = Ink.of(context);
    return Pressable(
      onTap: onTap,
      radius: 8,
      builder: (context, hover, down) => AnimatedScale(
        duration: const Duration(milliseconds: 100),
        scale: down ? .96 : 1,
        child: InkFade(
          color: hover && onTap != null ? tones.primary : ink,
          child: FitText(
            word,
            size: size,
            height: 1.12,
            align: TextAlign.center,
          ),
        ),
      ),
    );
  }
}
