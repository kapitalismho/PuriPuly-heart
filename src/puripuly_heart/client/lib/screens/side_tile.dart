import 'dart:async';

import 'package:flutter/widgets.dart';

import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';

class SideTile extends StatelessWidget {
  const SideTile(
    this.label,
    this.icon, {
    super.key,
    required this.on,
    required this.onTap,
    this.busy = false,
    this.enabled = true,
  });

  static const height = contentHeight - Depth.tile;

  final String label;
  final IconData icon;
  final bool on;
  final bool busy;
  final bool enabled;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => Dim(
    dim: !enabled,
    child: Slab(
      kind: tileKind(context),
      on: on || busy,
      toggle: true,
      label: label,
      onTap: enabled ? onTap : null,
      child: TileFace(
        icon: PowerIcon(icon, starting: busy),
        label: label,
      ),
    ),
  );
}

class PowerIcon extends StatefulWidget {
  const PowerIcon(this.icon, {super.key, required this.starting});

  final IconData icon;
  final bool starting;

  @override
  State<PowerIcon> createState() => _PowerIconState();
}

class _PowerIconState extends State<PowerIcon> {
  static const _patience = Duration(milliseconds: 800);
  static final _settle = Tween(
    begin: .84,
    end: 1.0,
  ).chain(CurveTween(curve: Curve$.back));
  static final _fade = CurveTween(curve: const Interval(.5, 1));

  Timer? _wait;
  bool _slow = false;

  @override
  void initState() {
    super.initState();
    _watch();
  }

  @override
  void didUpdateWidget(PowerIcon old) {
    super.didUpdateWidget(old);
    if (old.starting != widget.starting) {
      _watch();
    }
  }

  void _watch() {
    _wait?.cancel();
    _slow = false;
    if (widget.starting) {
      _wait = Timer(_patience, () => setState(() => _slow = true));
    }
  }

  @override
  void dispose() {
    _wait?.cancel();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => AnimatedSwitcher(
    duration: Time.turn,
    transitionBuilder: (child, shown) => FadeTransition(
      opacity: shown.drive(_fade),
      child: ScaleTransition(scale: shown.drive(_settle), child: child),
    ),
    child: _slow
        ? const Ring(key: ValueKey('ring'))
        : Glyph(widget.icon, key: const ValueKey('icon'), size: 80),
  );
}
