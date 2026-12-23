import 'package:flutter/widgets.dart';

import '../ui/fonts.dart';
import 'caption_column.dart';
import 'caption_slot_view.dart';
import 'plan.dart';

class CaptionView extends StatelessWidget {
  const CaptionView({
    super.key,
    required this.plan,
    required this.epoch,
    required this.turns,
    required this.lockWords,
    required this.onLock,
    required this.onDrag,
  });

  final CaptionPlan plan;
  final int epoch;
  final List<CaptionTurn> turns;
  final String lockWords;
  final VoidCallback onLock;
  final VoidCallback onDrag;

  @override
  Widget build(BuildContext context) {
    final scale = plan.scale;
    final radius = BorderRadius.circular(scale.radius);
    return GestureDetector(
      behavior: HitTestBehavior.opaque,
      onPanStart: plan.editing ? (_) => onDrag() : null,
      child: DecoratedBox(
        position: DecorationPosition.foreground,
        decoration: BoxDecoration(
          color: Color.from(
            alpha: plan.editing ? plan.opacity : 0,
            red: 0,
            green: 0,
            blue: 0,
          ),
          borderRadius: radius,
          backgroundBlendMode: BlendMode.dstOver,
        ),
        child: Stack(
          alignment: Alignment.center,
          children: [
            Positioned.fill(
              child: CaptionColumn(
                epoch: epoch,
                size: plan.size,
                gap: scale.gap,
                turns: turns,
                cards: [
                  for (final slot in plan.slots)
                    RepaintBoundary(
                      child: CaptionSlotView(plan: plan, slot: slot),
                    ),
                ],
              ),
            ),
            if (plan.divided) _Divider(size: scale.primary),
            if (plan.editing && plan.slots.isEmpty)
              _LockButton(words: lockWords, size: scale.primary, onTap: onLock),
          ],
        ),
      ),
    );
  }
}

class _Divider extends StatelessWidget {
  const _Divider({required this.size});

  final double size;

  @override
  Widget build(BuildContext context) {
    final edge = size * 2 / 132;
    final height = size * 8 / 132 + 2 * edge;
    return IgnorePointer(
      child: Container(
        width: size * 10,
        height: height,
        decoration: BoxDecoration(
          color: const Color(0xFFE6E6E6),
          border: Border.all(width: edge),
          borderRadius: BorderRadius.circular(height / 2),
        ),
      ),
    );
  }
}

class _LockButton extends StatefulWidget {
  const _LockButton({
    required this.words,
    required this.size,
    required this.onTap,
  });

  final String words;
  final double size;
  final VoidCallback onTap;

  @override
  State<_LockButton> createState() => _LockButtonState();
}

class _LockButtonState extends State<_LockButton> {
  bool _hover = false;
  bool _focus = false;

  @override
  Widget build(BuildContext context) {
    final size = widget.size < 44 ? 44.0 : widget.size;
    return Semantics(
      button: true,
      child: FocusableActionDetector(
        mouseCursor: SystemMouseCursors.click,
        onShowHoverHighlight: (on) => setState(() => _hover = on),
        onShowFocusHighlight: (on) => setState(() => _focus = on),
        actions: {
          ActivateIntent: CallbackAction<ActivateIntent>(
            onInvoke: (_) {
              widget.onTap();
              return null;
            },
          ),
        },
        child: GestureDetector(
          behavior: HitTestBehavior.opaque,
          onTap: widget.onTap,
          child: Container(
            width: estimatedWidth(widget.words, size) + 80,
            height: size + 24,
            alignment: Alignment.center,
            child: Text(
              widget.words,
              maxLines: 1,
              style: desktopCaptionStyle(size).copyWith(
                height: 1,
                fontWeight: FontWeight.bold,
                letterSpacing: 0,
                leadingDistribution: TextLeadingDistribution.proportional,
                color: _hover || _focus
                    ? const Color(0xFFFF6B6B)
                    : const Color(0xFFFDF9F8),
              ),
            ),
          ),
        ),
      ),
    );
  }
}
