import 'package:flutter/widgets.dart';

import '../ui/fit_text.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/press.dart';
import '../ui/tokens.dart';

class FlatTile extends StatelessWidget {
  const FlatTile(
    this.label,
    this.icon, {
    super.key,
    required this.on,
    required this.onTap,
    this.busy = false,
    this.enabled = true,
  });

  final String label;
  final IconData icon;
  final bool on;
  final bool busy;
  final bool enabled;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    final face = busy ? tones.surface : (on ? tones.active : tones.tonal);
    final ink = busy ? tones.primary : (on ? tones.onActive : tones.label);
    return Pressable(
      radius: panelRadius,
      face: face,
      label: label,
      toggled: on,
      onTap: enabled ? onTap : null,
      builder: (context, hover, down) => AnimatedScale(
        duration: const Duration(milliseconds: 200),
        curve: Curves.easeOut,
        scale: down && !busy ? .97 : (hover && !busy ? 1.02 : 1),
        child: AnimatedContainer(
          duration: Time.hover,
          curve: Curves.easeOut,
          decoration: BoxDecoration(
            color: face,
            borderRadius: BorderRadius.circular(panelRadius),
          ),
          child: InkFade(
            color: ink,
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                SizedBox.square(
                  dimension: 80,
                  child: Center(
                    child: busy ? const Ring() : Glyph(icon, size: 80),
                  ),
                ),
                const SizedBox(height: 10),
                FitText(label, size: 32),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
