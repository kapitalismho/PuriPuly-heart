import 'package:flutter/widgets.dart';

import '../core/protocol.dart';
import 'reading_text.dart';

double readingBand(double size) => (size * 1.24).ceilToDouble() + 2;

class AnnotatedText extends StatelessWidget {
  const AnnotatedText(
    this.text, {
    super.key,
    required this.style,
    required this.readingSize,
  });

  final ConversationText text;
  final TextStyle style;
  final double readingSize;

  @override
  Widget build(BuildContext context) {
    final readings = text.readings;
    final runs =
        readings != null && readings.any((span) => span.reading != null)
        ? [for (final span in readings) (span.text, span.reading)]
        : const <ReadingRun>[];
    return runs.isEmpty && !text.readingsPending
        ? Text(text.text, style: style)
        : ReadingParagraph(
            text: text.text,
            runs: runs,
            style: style,
            readingSize: readingSize,
            readingBand: readingBand(readingSize),
            align: TextAlign.start,
          );
  }
}
