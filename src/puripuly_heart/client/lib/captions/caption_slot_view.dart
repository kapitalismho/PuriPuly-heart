import 'package:flutter/widgets.dart';

import '../ui/fonts.dart';
import 'annotated_text.dart';
import 'plan.dart';
import 'reading_text.dart';

class CaptionSlotView extends StatelessWidget {
  const CaptionSlotView({super.key, required this.plan, required this.slot});

  final CaptionPlan plan;
  final CaptionSlot slot;

  @override
  Widget build(BuildContext context) {
    final scale = plan.scale;
    final width = slot.width - 2 * scale.across;
    return Center(
      child: Container(
        width: slot.width,
        height: plan.slotHeight,
        padding: EdgeInsets.symmetric(
          horizontal: scale.across,
          vertical: slot.annotated ? 0 : scale.down,
        ),
        decoration: BoxDecoration(
          color: Color.from(
            alpha: plan.editing ? 0 : plan.opacity,
            red: 0,
            green: 0,
            blue: 0,
          ),
          borderRadius: BorderRadius.circular(scale.radius),
        ),
        child: slot.annotated
            ? FixedCaptionSlot(
                primary: _paragraph(slot.main, scale.primary, 2),
                secondary: slot.keepsSub
                    ? _paragraph(slot.sub, scale.secondary, 1)
                    : null,
              )
            : Align(
                alignment: Alignment(0, slot.keepsSub ? -.08 : 0),
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    _region(
                      slot.main,
                      width,
                      scale.primary * captionLineHeight * 2,
                      Alignment(0, slot.keepsSub ? -.5 : 0),
                    ),
                    if (slot.keepsSub)
                      _region(
                        slot.sub,
                        width,
                        scale.secondary * captionLineHeight,
                        Alignment.center,
                      ),
                  ],
                ),
              ),
      ),
    );
  }

  TextStyle _style(CaptionLine line) => desktopCaptionStyle(line.size).copyWith(
    height: captionLineHeight,
    fontWeight: line.text.cjk ? FontWeight.w500 : FontWeight.w600,
    color: slot.block.color,
  );

  Widget _region(
    CaptionLine? line,
    double width,
    double height,
    Alignment alignment,
  ) => SizedBox(
    width: width,
    height: height,
    child: line == null
        ? null
        : Align(
            alignment: alignment,
            child: SizedBox(
              width: width,
              child: Text(
                line.text.shown,
                textAlign: TextAlign.center,
                maxLines: line.rows,
                overflow: TextOverflow.ellipsis,
                style: _style(line),
              ),
            ),
          ),
  );

  ReadingParagraph _paragraph(CaptionLine? line, double size, int rows) =>
      ReadingParagraph(
        text: line?.text.shown ?? '',
        runs: line?.text.runs ?? const [],
        style: line == null
            ? desktopCaptionStyle(size).copyWith(height: captionLineHeight)
            : _style(line),
        readingSize: line?.readingSize ?? 18,
        readingBand: line != null && line.text.annotated
            ? readingBand(line.readingSize)
            : 0,
        align: TextAlign.center,
        maxLines: rows,
      );
}
