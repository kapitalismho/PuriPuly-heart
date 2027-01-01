import 'package:flutter/widgets.dart';

import '../app/model.dart';
import 'fit_text.dart';
import 'press.dart';
import 'slab.dart';
import 'tokens.dart';

enum MenuWord {
  cut('menu.cut'),
  copy('menu.copy'),
  paste('menu.paste'),
  selectAll('menu.select_all');

  const MenuWord(this.key);

  final String key;
}

class EntryMenu extends StatefulWidget {
  const EntryMenu({
    super.key,
    required this.from,
    required this.anchor,
    required this.items,
    required this.onClose,
    this.group,
  });

  final BuildContext from;
  final Offset anchor;
  final List<(MenuWord, VoidCallback)> items;
  final VoidCallback onClose;
  final Object? group;

  static VoidCallback? _open;

  static bool dismiss() {
    final close = _open;
    close?.call();
    return close != null;
  }

  @override
  State<EntryMenu> createState() => _EntryMenuState();
}

class _EntryMenuState extends State<EntryMenu> {
  static const _width = 210.0;
  static const _row = 46.0;
  static const _pad = 8.0;

  late final VoidCallback _close = widget.onClose;

  @override
  void initState() {
    super.initState();
    EntryMenu._open = _close;
  }

  @override
  void dispose() {
    if (EntryMenu._open == _close) {
      EntryMenu._open = null;
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final from = widget.from;
    final root = AppRoot.keyOf(from);
    final app = from.app;
    final tones = Tones.of(from);
    final page = root.currentContext!.findRenderObject()! as RenderBox;
    final height = widget.items.length * _row + 2 * _pad;
    final at = page.globalToLocal(widget.anchor);
    final area = MatrixUtils.transformRect(
      page.getTransformTo(null),
      Offset(
            at.dx.clamp(8, designWidth - _width - 8),
            at.dy.clamp(8, designHeight - height - 8),
          ) &
          Size(_width, height),
    );
    return Stack(
      children: [
        Positioned.fromRect(
          rect: area,
          child: TapRegion(
            groupId: widget.group,
            onTapOutside: (_) => widget.onClose(),
            child: FittedBox(
              child: SizedBox(
                width: _width,
                height: height,
                child: TonesScope(
                  tones: tones,
                  child: AppScope(
                    model: app,
                    child: AppRoot(
                      root: root,
                      child: DefaultTextStyle(
                        style: DefaultTextStyle.of(from).style,
                        child: Ink(
                          color: tones.onContainer,
                          child: DecoratedBox(
                            decoration: BoxDecoration(
                              color: tones.container,
                              borderRadius: BorderRadius.circular(panelRadius),
                            ),
                            child: Padding(
                              padding: const EdgeInsets.all(_pad),
                              child: Column(
                                children: [
                                  for (final (word, act) in widget.items)
                                    _Row(app.text(word.key), () {
                                      act();
                                      widget.onClose();
                                    }),
                                ],
                              ),
                            ),
                          ),
                        ),
                      ),
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
      ],
    );
  }
}

class _Row extends StatelessWidget {
  const _Row(this.word, this.onTap);

  final String word;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    return SizedBox(
      height: _EntryMenuState._row,
      child: Pressable(
        focusable: false,
        label: word,
        onTap: onTap,
        builder: (context, hover, down) => AnimatedContainer(
          duration: Time.press,
          curve: Curve$.out,
          decoration: BoxDecoration(
            color: hover ? tones.skin : tones.container,
            borderRadius: BorderRadius.circular(10),
          ),
          child: Padding(
            padding: const EdgeInsets.symmetric(horizontal: 14),
            child: Align(
              alignment: Alignment.centerLeft,
              child: FitText(word, size: 22),
            ),
          ),
        ),
      ),
    );
  }
}
