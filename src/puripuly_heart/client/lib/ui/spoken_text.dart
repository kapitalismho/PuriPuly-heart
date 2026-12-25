import 'dart:math' as math;

import 'package:flutter/widgets.dart';

import '../app/model.dart';
import 'entry_menu.dart';
import 'fit_text.dart';
import 'fonts.dart';
import 'kit.dart';
import 'marked_lines.dart';
import 'slab.dart';
import 'tokens.dart';

class SpokenText extends StatelessWidget {
  const SpokenText(
    this.text, {
    super.key,
    required this.size,
    required this.height,
    this.language,
    this.color,
    this.cap,
    this.onSized,
    this.mark,
  });

  final String text;
  final double size;
  final double height;
  final String? language;
  final Color? color;
  final double? cap;
  final ValueChanged<double>? onSized;
  final Animation<double>? mark;

  @override
  Widget build(BuildContext context) {
    final style = languageStyle(
      DefaultTextStyle.of(context).style,
      language,
    ).copyWith(color: color ?? Ink.of(context), height: height);
    final words = keepWords(text);
    return LayoutBuilder(
      builder: (context, box) {
        final fitted = fittedSize(
          (size) => TextSpan(
            text: words,
            style: style.copyWith(fontSize: size),
          ),
          from: cap ?? size,
          maxWidth: box.maxWidth,
          maxHeight: box.maxHeight,
        );
        onSized?.call(fitted);
        final lines = fitted > smallestText || !box.hasBoundedHeight
            ? null
            : math.max(1, (box.maxHeight / (fitted * height)).floor());
        final shown = Text(
          words,
          style: style.copyWith(fontSize: fitted),
          maxLines: lines,
          overflow: lines == null ? null : TextOverflow.ellipsis,
          textWidthBasis: TextWidthBasis.parent,
          semanticsLabel: text,
        );
        return mark == null
            ? shown
            : MarkedLines(fill: mark!, size: fitted, child: shown);
      },
    );
  }
}

class PickableText extends StatefulWidget {
  const PickableText({super.key, required this.child, required this.onPicked});

  final Widget child;
  final void Function(String? text, VoidCallback clear) onPicked;

  @override
  State<PickableText> createState() => _PickableTextState();
}

class _PickableTextState extends State<PickableText> {
  final _region = GlobalKey<SelectableRegionState>();
  final _focus = FocusNode(canRequestFocus: false, skipTraversal: true);

  @override
  void dispose() {
    _focus.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => TapRegion(
    groupId: _region,
    onTapOutside: (_) => _region.currentState?.clearSelection(),
    child: DefaultSelectionStyle(
      selectionColor: Tones.of(context).stroke,
      cursorColor: Tones.of(context).primary,
      child: SelectableRegion(
        key: _region,
        focusNode: _focus,
        selectionControls: desktopEntryControls,
        contextMenuBuilder: (menu, region) => EntryMenu(
          from: context,
          anchor: region.contextMenuAnchors.primaryAnchor,
          onClose: region.hideToolbar,
          group: _region,
          items: [
            if (context.app.hasPick) (MenuWord.copy, context.app.copyPick),
            (
              MenuWord.selectAll,
              () => region.selectAll(SelectionChangedCause.toolbar),
            ),
          ],
        ),
        onSelectionChanged: (content) => widget.onPicked(
          content?.plainText.replaceAll('\u2060', ''),
          () => _region.currentState?.clearSelection(),
        ),
        child: widget.child,
      ),
    ),
  );
}
