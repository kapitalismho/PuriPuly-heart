import 'dart:async';

import 'package:flutter/widgets.dart';

import 'enter.dart';
import 'fit_text.dart';
import 'kit.dart';
import 'slab.dart';
import 'tokens.dart';

class WordKey extends StatelessWidget {
  const WordKey({
    super.key,
    required this.label,
    required this.value,
    required this.onTap,
    this.on = false,
    this.size = 26,
  });

  final String label;
  final String value;
  final VoidCallback onTap;
  final bool on;
  final double size;

  @override
  Widget build(BuildContext context) => Enter(
    kind: EnterKind.key,
    child: Slab(
      kind: keyKind(context, depth: Depth.key),
      width: double.infinity,
      height: 66,
      on: on,
      label: '$label $value',
      onTap: onTap,
      child: Padding(
        padding: const EdgeInsets.symmetric(horizontal: 20),
        child: Builder(
          builder: (context) => FittedBox(
            fit: BoxFit.scaleDown,
            child: Row(
              children: [
                FitText(label, size: size, height: 1.12),
                if (value.isNotEmpty) ...[
                  const SizedBox(width: 13),
                  Rolling(
                    value,
                    size: size,
                    color: on ? Ink.of(context) : Tones.of(context).on,
                  ),
                ],
              ],
            ),
          ),
        ),
      ),
    ),
  );
}

class Rolling extends StatefulWidget {
  const Rolling(
    this.text, {
    super.key,
    required this.size,
    required this.color,
    this.from,
    this.delay = Duration.zero,
    this.onRoll,
  });

  final String text;
  final double size;
  final Color color;
  final int Function()? from;
  final Duration delay;
  final VoidCallback? onRoll;

  @override
  State<Rolling> createState() => _RollingState();
}

class _RollingState extends State<Rolling> with SingleTickerProviderStateMixin {
  late final _roll = AnimationController(
    vsync: this,
    duration: Time.hover,
    value: 1,
  );
  late String _shown = widget.text;
  int _from = 1;
  Timer? _due;

  @override
  void didUpdateWidget(Rolling old) {
    super.didUpdateWidget(old);
    if (old.text == widget.text) {
      return;
    }
    _due?.cancel();
    _from = widget.from?.call() ?? 1;
    if (widget.delay == Duration.zero) {
      _show();
    } else {
      _due = Timer(widget.delay, () => setState(_show));
    }
  }

  void _show() {
    _shown = widget.text;
    _roll.forward(from: 0);
    widget.onRoll?.call();
  }

  @override
  void dispose() {
    _due?.cancel();
    _roll.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => AnimatedBuilder(
    animation: _roll,
    child: PlainValue(_shown, size: widget.size, color: widget.color),
    builder: (context, child) {
      final at = Curve$.cubic.transform(_roll.value);
      return Opacity(
        opacity: at.clamp(0, 1),
        child: Transform.translate(
          offset: Offset(0, _from * .35 * widget.size * (1 - at)),
          child: child,
        ),
      );
    },
  );
}

class PlainValue extends StatelessWidget {
  const PlainValue(
    this.text, {
    super.key,
    required this.size,
    required this.color,
  });

  final String text;
  final double size;
  final Color color;

  @override
  Widget build(BuildContext context) {
    final style = DefaultTextStyle.of(context).style
        .copyWith(fontSize: size, height: 1, color: color);
    return FittedBox(
      fit: BoxFit.scaleDown,
      child: Text(
        text,
        softWrap: false,
        style: style,
        strutStyle: StrutStyle.fromTextStyle(style, forceStrutHeight: true),
      ),
    );
  }
}
