import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/choosing.dart';
import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../core/catalog.dart';
import '../core/link.dart';
import '../core/protocol.dart';
import '../screens/deck.dart';
import '../ui/enter.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/tokens.dart';
import 'engine_cover.dart';
import 'language_cover.dart';

String presetName(Catalog text, PresetSlot slot) => slot.alias.isEmpty
    ? text('presets.slot', {'slot': slot.slot})
    : slot.alias;

String engineOf(Catalog text, Choosing choosing, String field) {
  final option = choosing.chosen(field);
  return option == null
      ? '${choosing[field] ?? ''}'
      : splitNote(text.option(option)).$1;
}

final class PresetCover extends CoverPage {
  PresetCover(this.slot);

  factory PresetCover.fresh(AppModel app, int slot) {
    final entry = app.slot(slot);
    if (entry != null && entry.values == null) {
      unawaited(
        app.core.link
            .run('presets.save', {
              'slot': slot,
              'slot_revision': entry.revision,
              'changes': const <String, Object?>{},
            })
            .then(app.report),
      );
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
  late final _choosing = _app.choosing(widget.slot);
  Roll _roll = const Roll(0, Offset.zero);

  void _swap(int row) {
    final fields = [languageFields[row * 2], languageFields[row * 2 + 1]];
    final source = fields[0][0];
    final target = fields[1][0];
    final auto = _choosing[source] == 'auto';
    setState(
      () => _roll = Roll(_roll.serial + 1, Offset.zero, swapped: row),
    );
    unawaited(
      _choosing.write({
        if (!auto) source: _choosing[target],
        target: auto ? _choosing['languages.target'] : _choosing[source],
      }),
    );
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
    return Stack(
      fit: StackFit.expand,
      children: [
        Positioned(
          left: sheetLeft,
          right: 160,
          top: 24,
          height: 76,
          child: Align(
            alignment: Alignment.centerLeft,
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
              left: 30,
              right: 30,
              top: 82,
              bottom: 160,
              child: LayoutBuilder(
                builder: (context, box) {
                  final width = (box.maxWidth - 72) / 2;
                  final own = cells.sublist(row * 2, row * 2 + 2);
                  final size = sharedSize(context, own, 46, width);
                  Widget cell(int side) => Expanded(
                    child: LanguageCell(
                      words: own[side],
                      size: size,
                      roll: _roll,
                      order: side,
                      row: row,
                      side: side,
                      align: side == 0
                          ? CrossAxisAlignment.end
                          : CrossAxisAlignment.start,
                      canAdd:
                          row == 0 &&
                          (side == 1 ||
                              (_choosing
                                      .rule('languages.secondary_source')
                                      ?.applies ??
                                  false)),
                      onTap: (word) => _app.nav.open(
                        LanguageCover(
                          languageFields[row * 2 + side][word],
                          slot: widget.slot,
                        ),
                      ),
                    ),
                  );
                  return Row(
                    children: [
                      cell(0),
                      const SizedBox(width: 16),
                      SwapKey(width: 40, size: 40, onTap: () => _swap(row)),
                      const SizedBox(width: 16),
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

  PresetSlot? get _entry => _app.slot(widget.slot);
  String get _standing => _app.text('presets.slot', {'slot': widget.slot});

  @override
  void initState() {
    super.initState();
    _focus.addListener(_moved);
    _app.core.presets.addListener(_changed);
    _changed();
  }

  void _changed() {
    if (!_focus.hasFocus && _entry != null) {
      _text.text = presetName(_app.text, _entry!);
    }
  }

  void _moved() {
    if (_focus.hasFocus) {
      _text.selection = TextSelection(
        baseOffset: 0,
        extentOffset: _text.text.length,
      );
    } else {
      unawaited(_save());
    }
    setState(() {});
  }

  Future<void> _save() async {
    final entry = _entry;
    final typed = _text.text.trim();
    final alias = typed == _standing ? '' : typed;
    if (entry == null || alias == entry.alias || typed.isEmpty) {
      _changed();
      return;
    }
    final place = _app.nav.place;
    final before = _app.facts();
    final Reply reply = await _app.core.run(
      PresetsRenameCommand(
        slot: widget.slot,
        slotRevision: entry.revision,
        alias: alias,
      ),
    );
    _app.edits.record(place, before, _app.facts());
    _app.report(reply);
    if (mounted) {
      _changed();
    }
  }

  @override
  void dispose() {
    if (_focus.hasFocus) {
      unawaited(_save());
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
