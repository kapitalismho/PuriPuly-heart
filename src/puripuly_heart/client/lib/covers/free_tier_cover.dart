import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/choosing.dart';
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
import '../ui/tokens.dart';
import 'engine_cover.dart';

final class FreeTierCover extends CoverPage {
  FreeTierCover({this.slot});

  static const _field = 'stt.cloud_free_tier_providers';

  final int? slot;

  @override
  String get name => 'free-tier';

  static List<String> _chosen(Choosing choosing) =>
      (choosing[_field] as List<Object?>? ?? const []).cast<String>();

  void _toggle(BuildContext context, Choosing choosing, Option option) {
    final chosen = _chosen(choosing);
    final value = option.value as String;
    if (chosen.contains(value)) {
      if (chosen.length == 1) {
        CoverScope.of(context).shake.value++;
        return;
      }
      unawaited(
        choosing.write({
          _field: [
            for (final other in chosen)
              if (other != value) other,
          ],
        }),
      );
      return;
    }
    void add() => unawaited(
      choosing.write({
        _field: [..._chosen(choosing), value],
      }),
    );
    if (lacksKey(option)) {
      openNeed(context.app, option.needs!, slot: slot, then: add);
    } else {
      add();
    }
  }

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    final choosing = app.choosing(slot);
    return ListenableBuilder(
      listenable: choosing,
      builder: (context, _) {
        final text = app.text;
        final chosen = _chosen(choosing);
        final options = choosing.rule(_field)?.options ?? const <Option>[];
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
                            kind: keyKind(
                              context,
                              depth: Depth.tile,
                              strong: true,
                            ),
                            height: 640,
                            on: chosen.contains(option.value),
                            onTap: () => _toggle(context, choosing, option),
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
