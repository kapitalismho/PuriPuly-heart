import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../app/needs.dart';
import '../core/protocol.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/slab.dart';
import 'engine_cover.dart';

final class FreeTierCover extends CoverPage {
  static const _field = 'stt.cloud_free_tier_providers';

  @override
  String get name => 'free-tier';

  void _toggle(AppModel app, Option option) {
    final chosen = [...app.core.settings.list(_field)];
    final value = option.value as String;
    if (chosen.contains(value)) {
      if (chosen.length == 1) {
        return;
      }
      chosen.remove(value);
      unawaited(app.change({_field: chosen}));
      return;
    }
    void add() => unawaited(
      app.change({
        _field: [...app.core.settings.list(_field), value],
      }),
    );
    if (lacksKey(option)) {
      openNeed(app, option.needs!, then: add);
    } else {
      add();
    }
  }

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    return ListenableBuilder(
      listenable: app.live,
      builder: (context, _) {
        final text = app.text;
        final chosen = app.core.settings.list(_field);
        final options = app.core.rule(_field)?.options ?? const <Option>[];
        return Stack(
          fit: StackFit.expand,
          children: [
            SheetTop.words(text('settings.cloud_free_tier')),
            SheetBody(
              child: Align(
                alignment: Alignment.topCenter,
                child: Row(
                  children: [
                    for (final (index, option) in options.indexed) ...[
                      if (index > 0) const SizedBox(width: 16),
                      Expanded(
                        child: Enter(
                          kind: EnterKind.key,
                          child: Slab(
                            kind: keyKind(context, depth: 16, strong: true),
                            height: 640,
                            on: chosen.contains(option.value),
                            onTap: () => _toggle(app, option),
                            label: text.option(option),
                            child: Padding(
                              padding: const EdgeInsets.all(24),
                              child: Column(
                                mainAxisAlignment: MainAxisAlignment.center,
                                children: [
                                  FitText(
                                    text.option(option),
                                    size: 40,
                                    lines: 2,
                                    height: 1.2,
                                    align: TextAlign.center,
                                  ),
                                  if (lacksKey(option))
                                    const Padding(
                                      padding: EdgeInsets.only(top: 30),
                                      child: DrawnIcon(Drawn.key, size: 56),
                                    ),
                                ],
                              ),
                            ),
                          ),
                        ),
                      ),
                    ],
                  ],
                ),
              ),
            ),
          ],
        );
      },
    );
  }
}
