import 'package:flutter/widgets.dart';

import '../app/model.dart';
import 'tokens.dart';

class Reverted extends StatefulWidget {
  const Reverted({super.key, required this.fields, required this.child});

  final Set<String> fields;
  final Widget child;

  @override
  State<Reverted> createState() => _RevertedState();
}

class _RevertedState extends State<Reverted>
    with SingleTickerProviderStateMixin {
  late final _pulse = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 300),
    value: 1,
  );
  late final AppModel _app = context.app;

  @override
  void initState() {
    super.initState();
    _app.reverted.addListener(_check);
  }

  void _check() {
    final keys = _app.reverted.value?.keys;
    if (keys != null && widget.fields.any(keys.contains)) {
      _pulse.forward(from: 0);
    }
  }

  @override
  void dispose() {
    _app.reverted.removeListener(_check);
    _pulse.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => ScaleTransition(
    scale: _pulse.drive(
      Tween(begin: .94, end: 1.0).chain(CurveTween(curve: Curve$.back)),
    ),
    child: widget.child,
  );
}
