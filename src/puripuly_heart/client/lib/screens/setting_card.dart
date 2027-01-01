import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../core/protocol.dart';
import '../covers/options_cover.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/kit.dart';
import '../ui/reverted.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'deck.dart';

class SettingCard extends StatelessWidget {
  const SettingCard({
    super.key,
    required this.title,
    required this.picture,
    required this.keys,
    this.open = false,
    this.narrow = false,
    this.lit = false,
  });

  final String title;
  final Widget picture;
  final List<Widget> keys;
  final bool open;
  final bool narrow;
  final bool lit;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    final side = narrow ? 16.0 : 20.0;
    return Stack(
      children: [
        Positioned(
          left: 0,
          right: 0,
          top: 80,
          bottom: narrow ? 280 : 260,
          child: IgnorePointer(
            child: AnimatedOpacity(
              duration: const Duration(milliseconds: 200),
              opacity: open ? 0 : 1,
              child: AnimatedSlide(
                duration: Time.move,
                curve: Curve$.cubic,
                offset: Offset(0, open ? -.17 : 0),
                child: AnimatedScale(
                  duration: Time.move,
                  curve: Curve$.cubic,
                  scale: open ? .8 : 1,
                  child: Center(
                    child: InkFade(
                      color: lit ? tones.primary : tones.skin,
                      child: picture,
                    ),
                  ),
                ),
              ),
            ),
          ),
        ),
        CardTitle(title, narrow: narrow),
        Positioned(
          left: side,
          right: side,
          bottom: 32,
          child: FoldKeys(open: open, keys: keys),
        ),
      ],
    );
  }
}

class CardTitle extends StatelessWidget {
  const CardTitle(this.text, {super.key, this.narrow = false, this.right = 20});

  final String text;
  final bool narrow;
  final double right;

  @override
  Widget build(BuildContext context) {
    final size = narrow ? 36.0 : 44.0;
    final least = narrow ? 22.0 : 30.0;
    return Positioned(
      left: narrow ? 22 : 24,
      right: right,
      top: 24,
      child: LayoutBuilder(
        builder: (context, box) =>
            sharedSize(
                  context,
                  [
                    [text],
                  ],
                  size,
                  box.maxWidth,
                ) <
                least
            ? FitText(text, size: narrow ? 26 : 32, lines: 2, height: 1.1)
            : FitText(text, size: size, height: 1.1),
      ),
    );
  }
}

class FoldKeys extends StatefulWidget {
  const FoldKeys({super.key, required this.open, required this.keys});

  final bool open;
  final List<Widget> keys;

  @override
  State<FoldKeys> createState() => _FoldKeysState();
}

class _FoldKeysState extends State<FoldKeys> {
  int _changes = 0;

  @override
  void didUpdateWidget(FoldKeys old) {
    super.didUpdateWidget(old);
    if (old.open != widget.open) {
      _changes++;
    }
  }

  @override
  Widget build(BuildContext context) {
    final list = Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        for (final (index, key) in widget.keys.indexed) ...[
          if (index > 0) const SizedBox(height: 20),
          key,
        ],
      ],
    );
    return _changes == 0
        ? list
        : EnterScope(key: ValueKey(_changes), child: list);
  }
}

List<Widget> optionKeys(
  BuildContext context,
  String field, {
  int noteLines = 1,
  void Function(Option option)? onPicked,
}) {
  final app = context.app;
  final chosen = app.core.settings[field];
  return [
    for (final option in app.core.rule(field)?.options ?? const <Option>[])
      Reverted(
        fields: {field},
        child: KeyCap(
          app.text.option(option),
          size: KeySize.middle,
          height: noteLines > 1 && option.description != null ? 108 : null,
          note: switch (option.description) {
            null => '',
            final about => app.text.any(about),
          },
          noteLines: noteLines,
          on: option.value == chosen,
          enabled: option.selectable,
          onBlocked: () => pickOption(app, field, option),
          onTap: () {
            if (onPicked == null) {
              pickOption(app, field, option);
            } else {
              onPicked(option);
            }
            app.nav.setFold(null);
          },
        ),
      ),
  ];
}

class ToggleKey extends StatelessWidget {
  const ToggleKey(
    this.field,
    this.label, {
    super.key,
    this.size = KeySize.plain,
    this.height,
    this.textSize,
  });

  final String field;
  final String label;
  final KeySize size;
  final double? height;
  final double? textSize;

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    return ListenableBuilder(
      listenable: app.live,
      builder: (context, _) {
        final rule = app.core.rule(field);
        final on = app.core.settings.flag(field);
        return Reverted(
          fields: {field},
          child: KeyCap(
            app.text(label),
            size: size,
            height: height,
            textSize: textSize,
            on: on && (rule?.applies ?? true),
            enabled: rule?.applies ?? true,
            onBlocked: () =>
                rule?.reason == null ? null : app.tell(rule!.reason!),
            onTap: () => app.change({field: !on}),
          ),
        );
      },
    );
  }
}

class SettingTile extends StatelessWidget {
  const SettingTile(this.field, this.label, this.picture, {super.key});

  final String field;
  final String label;
  final Widget picture;

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    return ListenableBuilder(
      listenable: app.live,
      builder: (context, _) {
        final on = app.core.settings.flag(field);
        return Reverted(
          fields: {field},
          child: SwitchTile(
            label: app.text(label),
            picture: picture,
            on: on,
            onTap: () => app.change({field: !on}),
          ),
        );
      },
    );
  }
}

class SwitchTile extends StatelessWidget {
  const SwitchTile({
    super.key,
    required this.label,
    required this.picture,
    required this.on,
    required this.onTap,
  });

  final String label;
  final Widget picture;
  final bool on;
  final VoidCallback? onTap;

  @override
  Widget build(BuildContext context) => Slab(
    kind: tileKind(context),
    on: on,
    toggle: true,
    label: label,
    onTap: onTap,
    child: TileFace(
      icon: picture,
      label: label,
      size: 36,
      gap: 34,
      padding: 22,
      lines: 2,
      labelHeight: 90,
      lineHeight: 1.2,
    ),
  );
}
