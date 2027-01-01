import 'package:flutter/widgets.dart';

import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/icons.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';

class SlabCard extends StatelessWidget {
  const SlabCard({
    super.key,
    required this.label,
    required this.onTap,
    this.word,
    this.icon,
    this.about = '',
    this.hot = false,
    this.lines = 2,
  });

  final String label;
  final VoidCallback? onTap;
  final String? word;
  final Drawn? icon;
  final String about;
  final bool hot;
  final int lines;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    final ink = hot
        ? tones.onActive
        : (tones.dark ? tones.on : tones.onContainer);
    return Enter(
      kind: EnterKind.item,
      child: Slab(
        kind: SlabKind(
          depth: Depth.tile,
          radius: panelRadius,
          face: hot ? tones.active : tones.tonal,
          edge: hot ? tones.activeEdge : tones.edge,
          ink: ink,
          hoverLift: 2,
        ),
        onTap: onTap,
        label: about.isEmpty ? label : '$label, $about',
        child: Stack(
          fit: StackFit.expand,
          children: [
            if (word case final word?)
              Positioned(
                left: 28,
                top: 18,
                child: FitText(word, size: 112, height: 1.1, opacity: .42),
              ),
            if (icon case final icon?)
              Positioned(
                left: 28,
                top: 30,
                child: DrawnIcon(
                  icon,
                  size: 104,
                  color: ink.withValues(alpha: .34),
                ),
              ),
            Positioned(
              left: 30,
              right: 30,
              bottom: 28,
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  FitText(label, size: 42, lines: lines, height: 1.2),
                  if (about.isNotEmpty) ...[
                    const SizedBox(height: 21),
                    SizedBox(
                      height: 70,
                      child: FitText(about, size: 24, lines: 2, height: 1.35),
                    ),
                  ],
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}
