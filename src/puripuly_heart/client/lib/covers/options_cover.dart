import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../app/needs.dart';
import '../core/protocol.dart';
import '../ui/fit_text.dart';
import '../ui/glide.dart';
import '../ui/kit.dart';
import '../ui/tokens.dart';
import 'engine_cover.dart';

Future<void> pickOption(
  AppModel app,
  String field,
  Option option, {
  CoverPage? page,
}) async {
  if (!option.selectable) {
    if (option.reason case final reason?) {
      app.tell(reason);
    }
    return;
  }
  void write() => unawaited(app.change({field: option.value}));
  if (lacksKey(option)) {
    openNeed(app, option.needs!, then: write);
    return;
  }
  write();
  if (page != null) {
    await Future<void>.delayed(const Duration(milliseconds: 190));
    app.nav.close(page: page);
  }
}

final class OptionsCover extends CoverPage {
  OptionsCover(this.field, this.title);

  final String field;
  final String title;

  @override
  String get name => 'options:$field';

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    if (field.startsWith('audio.')) {
      unawaited(app.run(const AudioRefreshDevicesCommand()));
    }
    return ListenableBuilder(
      listenable: app.live,
      builder: (context, _) {
        final options = app.core.rule(field)?.options ?? const <Option>[];
        final chosen = app.core.settings[field];
        final sections = <String, List<Option>>{};
        for (final option in options) {
          (sections[option.section?.id ?? ''] ??= []).add(option);
        }
        return Stack(
          fit: StackFit.expand,
          children: [
            SheetTop.words(app.text(title)),
            SheetBody(
              top: sections.length < 2 ? 114 : 118,
              bottom: 0,
              left: sheetLeft - 6,
              right: 58,
              child: sections.length < 2
                  ? _list(context, options, chosen, KeySize.value)
                  : Row(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        for (final (index, MapEntry(:key, :value))
                            in sections.entries.indexed) ...[
                          if (index > 0) const SizedBox(width: 20),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                Padding(
                                  padding: const EdgeInsets.fromLTRB(
                                    10,
                                    0,
                                    0,
                                    12,
                                  ),
                                  child: FitText(
                                    app.text(key),
                                    size: 28,
                                    color: Tones.of(context).label,
                                  ),
                                ),
                                Expanded(
                                  child: _list(
                                    context,
                                    value,
                                    chosen,
                                    KeySize.middle,
                                  ),
                                ),
                              ],
                            ),
                          ),
                        ],
                      ],
                    ),
            ),
          ],
        );
      },
    );
  }

  Widget _list(
    BuildContext context,
    List<Option> options,
    Object? chosen,
    KeySize size,
  ) {
    final app = context.app;
    final step = size.height + 24;
    final at = options.indexWhere((option) => option.value == chosen);
    return Glide(
      start: math.max(0, (at - 4) * step),
      builder: (context, controller) => ListView.builder(
        controller: controller,
        padding: const EdgeInsets.fromLTRB(6, 4, 6, 40),
        itemExtent: step,
        itemCount: options.length,
        itemBuilder: (context, index) {
          final option = options[index];
          return Align(
            alignment: Alignment.topCenter,
            child: KeyCap(
              app.text.option(option),
              size: size,
              note: describe(app.text, option),
              on: option.value == chosen,
              enabled: option.selectable,
              onBlocked: () => pickOption(app, field, option),
              onTap: () => pickOption(app, field, option, page: this),
            ),
          );
        },
      ),
    );
  }
}
