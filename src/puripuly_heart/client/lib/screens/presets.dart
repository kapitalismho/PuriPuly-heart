import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/choosing.dart';
import '../app/model.dart';
import '../app/stage.dart';
import '../core/catalog.dart';
import '../core/protocol.dart';
import '../covers/preset_cover.dart';
import '../ui/fit_text.dart';
import '../ui/fonts.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/press.dart';
import '../ui/reverted.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'deck.dart';

class PresetsScreen extends StatelessWidget {
  const PresetsScreen({super.key});

  @override
  Widget build(BuildContext context) => Board(
    panels: [
      for (var slot = 1; slot <= 3; slot++)
        PanelSpec(
          id: 'preset$slot',
          box: Rect.fromLTWH((slot - 1) * 373.3, 0, 357.3, 673),
          child: _Column(slot),
        ),
    ],
  );
}

class _Column extends StatefulWidget {
  const _Column(this.slot);

  final int slot;

  @override
  State<_Column> createState() => _ColumnState();
}

class _ColumnState extends State<_Column> {
  late final AppModel _app = context.app;
  late final Choosing _choosing = _app.choosing(widget.slot);
  final _shake = ValueNotifier(0);
  bool _hover = false;

  @override
  void initState() {
    super.initState();
    _app.refusedPreset.addListener(_refused);
  }

  @override
  void dispose() {
    _app.refusedPreset.removeListener(_refused);
    _shake.dispose();
    super.dispose();
  }

  void _refused() {
    if (_app.refusedPreset.value == widget.slot) {
      _shake.value++;
    }
  }

  Future<void> _press(PresetSlot entry) async {
    if (entry.values == null) {
      _app.nav.open(PresetCover.fresh(_app, widget.slot));
      return;
    }
    if (entry.state == PresetSlotState.unavailable) {
      _shake.value++;
      _app.explain(entry);
      return;
    }
    if (_app.resting(entry)) {
      return;
    }
    if (!await _app.applyPreset(widget.slot) && mounted) {
      _shake.value++;
    }
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: Listenable.merge([
      _choosing,
      _app.core.presets,
      _app.core.catalog,
    ]),
    builder: (context, _) {
      final entry = _app.slot(widget.slot);
      if (entry == null) {
        return const SizedBox.shrink();
      }
      final empty = entry.values == null;
      return MouseRegion(
        onEnter: (_) => setState(() => _hover = true),
        onExit: (_) => setState(() => _hover = false),
        child: ShakeOn(
          signal: _shake,
          child: Reverted(
            fields: {'preset.${widget.slot}'},
            child: Slab(
              kind: tileKind(context),
              on: !empty && entry.active,
              label: empty
                  ? _app.text('presets.deck.create')
                  : presetName(_app.text, entry),
              onTap: () => unawaited(_press(entry)),
              child: empty
                  ? Center(
                      child: InkFade(
                        color: _hover
                            ? Tones.of(context).primary
                            : Tones.of(context).skin,
                        child: const FitText('+', size: 150),
                      ),
                    )
                  : _face(context, entry),
            ),
          ),
        ),
      );
    },
  );

  Widget _face(BuildContext context, PresetSlot entry) {
    final text = _app.text;
    final state = switch (entry.state) {
      PresetSlotState.notRunning => text('presets.state.not_running'),
      _ => null,
    };
    final dim = entry.state == PresetSlotState.unavailable ? dimmed : 1.0;
    final cells = [
      for (final cell in Pairs.of((key) => _choosing[key]).cells)
        [for (final code in cell) shortLanguage(text, code)],
    ];
    return Builder(
      builder: (context) => Stack(
        children: [
          Positioned(
            left: 24,
            right: 84,
            top: 20,
            child: FitText(presetName(text, entry), size: 36, height: 1.1),
          ),
          if (state != null)
            Positioned(
              left: 24,
              right: 84,
              top: 62,
              child: FitText(state, size: 18, height: 1.1, opacity: .8),
            ),
          Positioned(
            right: 18,
            top: 14,
            child: _Pen(
              shown: _hover || entry.active,
              onTap: () => _app.nav.open(PresetCover(widget.slot)),
            ),
          ),
          Positioned(
            left: 26,
            right: 24,
            top: 84,
            height: 238,
            child: Opacity(
              opacity: dim,
              child: _half(0, 'recognition.self', cells),
            ),
          ),
          for (final top in const [328.0, 594.0])
            Positioned(
              left: 26,
              right: 24,
              top: top,
              height: 3,
              child: Opacity(
                opacity: .16,
                child: DecoratedBox(
                  decoration: BoxDecoration(
                    color: Ink.of(context),
                    borderRadius: BorderRadius.circular(2),
                  ),
                ),
              ),
            ),
          Positioned(
            left: 26,
            right: 24,
            top: 340,
            height: 238,
            child: Opacity(
              opacity: dim,
              child: _half(1, 'recognition.peer', cells),
            ),
          ),
          Positioned(
            left: 26,
            right: 24,
            top: 606,
            height: 32,
            child: Opacity(
              opacity: dim,
              child: _engine(Icons$.translate, 'translation.selection'),
            ),
          ),
        ],
      ),
    );
  }

  Widget _engine(IconData icon, String field) {
    final option = _choosing.chosen(field);
    final (name, note) = option == null
        ? ('${_choosing[field] ?? ''}', '')
        : splitNote(_app.text.option(option));
    return Builder(
      builder: (context) {
        final ink = Ink.of(context);
        return Row(
          children: [
            Opacity(opacity: .75, child: Glyph(icon, size: 32)),
            const SizedBox(width: 14),
            Expanded(
              child: FitText.rich(
                (size) => TextSpan(
                  text: keepWords(name.replaceFirst(' 35B A3B', '')),
                  children: [
                    if (note.isNotEmpty)
                      TextSpan(
                        text: ' ${keepWords(note)}',
                        style: TextStyle(
                          fontSize: size * .74,
                          color: ink.withValues(alpha: .75),
                        ),
                      ),
                  ],
                ),
                size: 25,
              ),
            ),
          ],
        );
      },
    );
  }

  Widget _half(int row, String engine, List<List<String>> cells) => Column(
    children: [
      SizedBox(
        height: 40,
        child: _engine(row == 0 ? Icons$.mic : Icons$.headset, engine),
      ),
      const SizedBox(height: 4),
      Expanded(
        child: LayoutBuilder(
          builder: (context, box) {
            final own = cells.sublist(row * 2, row * 2 + 2);
            final size = sharedSize(
              context,
              cells,
              48,
              (box.maxWidth - 46) / 2,
            );
            Widget cell(int side) => Expanded(
              child: Column(
                mainAxisAlignment: MainAxisAlignment.center,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  for (final (index, word) in own[side].indexed) ...[
                    if (index > 0) const SizedBox(height: 4),
                    FitText(word, size: size, height: 1.12),
                  ],
                ],
              ),
            );
            return Row(
              children: [
                cell(0),
                const SizedBox(width: 7),
                const SizedBox(
                  width: 32,
                  child: Opacity(
                    opacity: .5,
                    child: DrawnIcon(Drawn.arrow, size: 32),
                  ),
                ),
                const SizedBox(width: 7),
                cell(1),
              ],
            );
          },
        ),
      ),
    ],
  );
}

class _Pen extends StatelessWidget {
  const _Pen({required this.shown, required this.onTap});

  final bool shown;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final ink = Ink.of(context);
    return AnimatedOpacity(
      duration: Time.hover,
      curve: Curve$.out,
      opacity: shown ? 1 : 0,
      child: Pressable(
        onTap: onTap,
        radius: 29,
        label: context.app.text('presets.edit'),
        builder: (context, hover, down) => Squeeze(
          down: down,
          child: AnimatedContainer(
            duration: Time.press,
            curve: Curve$.out,
            width: 58,
            height: 58,
            decoration: BoxDecoration(
              color: ink.withValues(alpha: hover ? .24 : .14),
              borderRadius: BorderRadius.circular(29),
            ),
            child: const Center(child: DrawnIcon(Drawn.pen, size: 28)),
          ),
        ),
      ),
    );
  }
}
