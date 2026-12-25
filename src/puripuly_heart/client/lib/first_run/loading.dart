import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/shell.dart';
import '../screens/about.dart';
import '../ui/kit.dart';
import '../ui/rise.dart';
import '../ui/tokens.dart';
import 'film.dart';

class LoadingCover extends StatefulWidget {
  const LoadingCover({super.key});

  @override
  State<LoadingCover> createState() => _LoadingCoverState();
}

class _LoadingCoverState extends State<LoadingCover>
    with SingleTickerProviderStateMixin {
  late final AppModel _app = context.app;
  late final _shown = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 200),
    value: 1,
  )..addStatusListener((_) => setState(() {}));

  @override
  void initState() {
    super.initState();
    _app.waiting.addListener(_changed);
  }

  @override
  void dispose() {
    _app.waiting.removeListener(_changed);
    _shown.dispose();
    super.dispose();
  }

  void _changed() => _app.waiting.value ? _shown.forward() : _shown.reverse();

  @override
  Widget build(BuildContext context) {
    if (_shown.isDismissed) {
      return const SizedBox.shrink();
    }
    final waiting = _app.waiting.value;
    final tones = Tones.of(context);
    return IgnorePointer(
      ignoring: !waiting,
      child: BlockSemantics(
        blocking: waiting,
        child: FadeTransition(
          opacity: _shown,
          child: ColoredBox(
            color: tones.active,
            child: Stack(
              fit: StackFit.expand,
              children: [
                const Positioned(
                  left: 34,
                  top: 39,
                  child: ExcludeSemantics(child: BigWord('Puri\nPuly')),
                ),
                Positioned(
                  left: 770,
                  top: 231.6,
                  child: ExcludeSemantics(
                    child: BigWord('<3', size: 290, color: tones.soft),
                  ),
                ),
                Positioned.fromRect(
                  rect: Film.startKey,
                  child: Rise(
                    by: 0,
                    delay: const Duration(milliseconds: 1200),
                    child: Semantics(
                      label: _app.text('core.starting'),
                      child: Center(child: Ring(color: tones.onActive)),
                    ),
                  ),
                ),
                const Positioned(
                  left: 0,
                  right: 0,
                  top: 0,
                  height: titleKeySize,
                  child: DragArea(),
                ),
                Positioned(
                  right: 0,
                  top: 0,
                  child: TitleKeys(ink: tones.onActive),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
