import 'package:flutter/widgets.dart';

const designWidth = 1136.0;
const designHeight = 850.0;
const contentLeft = 16.0;
const contentTop = 64.0;
const contentWidth = 1104.0;
const contentHeight = 689.0;
const deckHang = 13.0;
const titleKeySize = 52.0;
const barHeight = 80.0;
const windowRadius = 14.0;
const panelRadius = 16.0;
const keyRadius = 18.0;
const dimmed = .45;

abstract final class Depth {
  static const small = 7.0;
  static const key = 9.0;
  static const value = 12.0;
  static const tile = 16.0;
}

abstract final class Curve$ {
  static const back = Cubic(.175, .885, .32, 1.275);
  static const cubic = Cubic(.215, .61, .355, 1);
  static const out = Cubic(0, 0, .58, 1);
}

abstract final class Time {
  static const tap = Duration(milliseconds: 100);
  static const press = Duration(milliseconds: 160);
  static const hover = Duration(milliseconds: 190);
  static const pop = Duration(milliseconds: 230);
  static const text = Duration(milliseconds: 260);
  static const shake = Duration(milliseconds: 280);
  static const enter = Duration(milliseconds: 320);
  static const move = Duration(milliseconds: 420);
  static const turn = Duration(milliseconds: 320);
  static const theme = Duration(milliseconds: 220);
}

final class Tones {
  const Tones({
    required this.dark,
    required this.bg,
    required this.surface,
    required this.on,
    required this.panel,
    required this.line,
    required this.primary,
    required this.onPrimary,
    required this.container,
    required this.onContainer,
    required this.label,
    required this.tonal,
    required this.edge,
    required this.active,
    required this.onActive,
    required this.skin,
    required this.warn,
    required this.onWarn,
    required this.well,
    required this.face,
    required this.stroke,
    required this.pale,
    required this.soft,
    required this.shade,
  });

  final bool dark;
  final Color bg;
  final Color surface;
  final Color on;
  final Color panel;
  final Color line;
  final Color primary;
  final Color onPrimary;
  final Color container;
  final Color onContainer;
  final Color label;
  final Color tonal;
  final Color edge;
  final Color active;
  final Color onActive;
  final Color skin;
  final Color warn;
  final Color onWarn;
  final Color well;
  final Color face;
  final Color stroke;
  final Color pale;
  final Color soft;
  final Color shade;

  Color get activeEdge => deepen(active, .74);
  Color get warnEdge => deepen(warn, .74);
  Color get primaryEdge => deepen(primary, .72);

  static final light = Tones(
    dark: false,
    bg: const Color(0xFFFDF9F8),
    surface: const Color(0xFFFDF1F0),
    on: const Color(0xFF554847),
    panel: const Color(0xFFFFFFFF),
    line: const Color(0xFFEDE2DF),
    primary: const Color(0xFFFF6B6B),
    onPrimary: const Color(0xFFFFFFFF),
    container: const Color(0xFFFFDAD8),
    onContainer: const Color(0xFF733332),
    label: const Color(0xFFB9827D),
    tonal: const Color(0xFFFBE3E1),
    edge: const Color(0xFFF2C5C0),
    active: const Color(0xFFFF6B6B),
    onActive: const Color(0xFFFFFFFF),
    skin: const Color(0xFFF5C6C1),
    warn: const Color(0xFFFF8A65),
    onWarn: const Color(0xFFFFFFFF),
    well: const Color(0xFFF9E4E2),
    face: mix(const Color(0xFFFDF1F0), .3, const Color(0xFFFFFFFF)),
    stroke: mix(const Color(0xFFFF6B6B), .38, const Color(0xFFFDF1F0)),
    pale: mix(const Color(0xFFFF6B6B), .14, const Color(0xFFFDF1F0)),
    soft: const Color(0xFFFFC9C6),
    shade: const Color(0xFF602228),
  );

  static final night = Tones(
    dark: true,
    bg: const Color(0xFF2C2836),
    surface: const Color(0xFF373243),
    on: const Color(0xFFF2EEF7),
    panel: const Color(0xFF24202D),
    line: const Color(0xFF59526C),
    primary: const Color(0xFFF396A8),
    onPrimary: const Color(0xFF2A161C),
    container: const Color(0xFF623C4D),
    onContainer: const Color(0xFFFCDFE6),
    label: const Color(0xFFD5B0BE),
    tonal: const Color(0xFF473646),
    edge: const Color(0xFF6A4354),
    active: const Color(0xFF623C4D),
    onActive: const Color(0xFFFCDFE6),
    skin: const Color(0xFF5C4B66),
    warn: const Color(0xFF4D3E72),
    onWarn: const Color(0xFFE8DFFF),
    well: const Color(0xFF2C2836),
    face: const Color(0xFF4A4358),
    stroke: mix(const Color(0xFFF396A8), .44, const Color(0xFF373243)),
    pale: mix(const Color(0xFFF396A8), .16, const Color(0xFF373243)),
    soft: const Color(0xFFA8687F),
    shade: const Color(0xFF08040E),
  );

  static Tones of(BuildContext context) =>
      context.dependOnInheritedWidgetOfExactType<TonesScope>()!.tones;
}

Color mix(Color color, double share, Color with_) =>
    Color.lerp(with_, color, share)!;

Color deepen(Color color, double share) =>
    mix(color, share, const Color(0xFF000000));

class TonesScope extends InheritedWidget {
  const TonesScope({super.key, required this.tones, required super.child});

  final Tones tones;

  @override
  bool updateShouldNotify(TonesScope oldWidget) => tones != oldWidget.tones;
}
