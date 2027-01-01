import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/choosing.dart';
import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../app/needs.dart';
import '../core/catalog.dart';
import '../core/protocol.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/glide.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/list_bar.dart';
import '../ui/press.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'free_tier_cover.dart';
import 'server_cover.dart';

String describe(Catalog text, Option option) => switch (option.description) {
  null => '',
  final about => text.any(about),
};

final class EngineCover extends CoverPage {
  EngineCover(this.field, {this.slot});

  final String field;
  final int? slot;

  @override
  String get name => 'engine:$field:${slot ?? ''}';

  static String heading(String field) => switch (field) {
    'recognition.self' => 'settings.section.stt',
    'recognition.peer' => 'settings.section.peer_stt',
    _ => 'settings.section.translation',
  };

  @override
  Widget build(BuildContext context) =>
      _EngineSheet(page: this, choosing: context.app.choosing(slot));
}

class _EngineSheet extends StatelessWidget {
  const _EngineSheet({required this.page, required this.choosing});

  final EngineCover page;
  final Choosing choosing;

  static const _recognition = [
    ['cloud', 'all_in_one'],
    ['gpu_inference'],
    ['cpu_inference'],
    ['custom'],
  ];
  static const _translation = [
    ['local'],
    ['all_in_one', 'others'],
    ['user_settings'],
  ];

  Future<void> _pick(BuildContext context, Option option) async {
    final app = context.app;
    final origin = PressOrigin.current;
    final needs = option.available ? null : option.needs;
    if (!option.selectable) {
      if (option.reason case final reason?) {
        app.tell(reason);
      }
      return;
    }
    if (needs != null &&
        (needs.kind == NeedKind.credential || needs.kind == NeedKind.account)) {
      openNeed(
        app,
        needs,
        slot: page.slot,
        then: () async {
          unawaited(_write(app, option.value));
          await Future<void>.delayed(Time.move);
          app.nav.close(page: page);
        },
      );
      return;
    }
    final server = switch (option.value) {
      'custom_offline' || 'custom_realtime' => Server.recognition,
      'local_llm' => Server.translation,
      _ => null,
    };
    if (option.value == choosing[page.field]) {
      if (option.value == 'rolling_free') {
        app.nav.open(FreeTierCover(slot: page.slot));
      } else if (server != null) {
        app.nav.open(ServerCover(server, slot: page.slot));
      } else {
        app.nav.close(page: page);
      }
      return;
    }
    final open = switch (needs) {
      Need(kind: NeedKind.server || NeedKind.extension) => true,
      Need(id: 'translation.http_extension_id') => true,
      _ => false,
    };
    final written = _write(app, option.value);
    if (open) {
      await written;
      openNeed(app, needs!, slot: page.slot, origin: origin);
      return;
    }
    await Future<void>.delayed(Time.hover);
    app.nav.close(page: page);
  }

  Future<void> _write(AppModel app, Object? value) async {
    if (!await choosing.write({page.field: value})) {
      return;
    }
    if (choosing.chosen(page.field)
        case Option(
          value: final chosen,
          available: false,
          needs: null,
          :final reason?,
        )
        when chosen == value) {
      app.tell(reason);
    }
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: choosing,
    builder: (context, _) {
      final app = context.app;
      final text = app.text;
      final options = choosing.rule(page.field)?.options ?? const <Option>[];
      final best = [
        for (final option in options)
          if (option.section?.id.contains('.recommended') ?? false) option,
      ];
      final groups = page.field == 'translation.selection'
          ? _translation
          : _recognition;
      final chosen = choosing[page.field];
      Widget big(Option option) => _BigKey(
        option: option,
        on: option.value == chosen,
        onTap: () => _pick(context, option),
      );
      Widget small(Option option) => _SmallKey(
        option: option,
        on: option.value == chosen,
        onTap: () => _pick(context, option),
      );
      return Stack(
        fit: StackFit.expand,
        children: [
          SheetTop.words(text(EngineCover.heading(page.field))),
          SheetBody(
            top: 110,
            bottom: 0,
            left: sheetLeft - 6,
            right: 58 - ListBar.width,
            child: Glide(
              bar: true,
              builder: (context, controller) => SingleChildScrollView(
                controller: controller,
                padding: const EdgeInsets.fromLTRB(6, 8, 6 + ListBar.width, 34),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Row(
                      children: [
                        for (final (index, option) in best.indexed) ...[
                          if (index > 0) const SizedBox(width: 16),
                          Expanded(child: big(option)),
                        ],
                      ],
                    ),
                    const SizedBox(height: 38),
                    Row(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        for (final (index, group) in groups.indexed) ...[
                          if (index > 0) const SizedBox(width: 16),
                          Expanded(
                            child: Column(
                              crossAxisAlignment: CrossAxisAlignment.start,
                              children: [
                                for (final section in group) ...[
                                  if (options
                                          .where(
                                            (option) =>
                                                option.section?.id.endsWith(
                                                  '.$section',
                                                ) ??
                                                false,
                                          )
                                          .toList()
                                      case final list when list.isNotEmpty) ...[
                                    SheetHeading(
                                      text.message(list.first.section!),
                                    ),
                                    for (final option in list) small(option),
                                  ],
                                ],
                              ],
                            ),
                          ),
                        ],
                      ],
                    ),
                  ],
                ),
              ),
            ),
          ),
        ],
      );
    },
  );
}

class SheetHeading extends StatelessWidget {
  const SheetHeading(this.text, {super.key, this.size = 22});

  final String text;
  final double size;

  @override
  Widget build(BuildContext context) => Padding(
    padding: const EdgeInsets.only(left: 4, bottom: 12),
    child: FitText(
      text,
      size: size,
      height: 1.2,
      color: Tones.of(context).label,
    ),
  );
}

bool lacksKey(Option option) =>
    !option.available &&
    (option.needs?.kind == NeedKind.credential ||
        option.needs?.kind == NeedKind.account);

class _BigKey extends StatelessWidget {
  const _BigKey({required this.option, required this.on, required this.onTap});

  final Option option;
  final bool on;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final text = context.app.text;
    final tones = Tones.of(context);
    final (name, note) = splitNote(text.option(option));
    final missing = lacksKey(option);
    final more = on && option.value == 'rolling_free';
    return Enter(
      kind: EnterKind.key,
      child: Slab(
        kind: keyKind(
          context,
          depth: Depth.tile,
          tone: KeyTone.tonal,
          calm: true,
        ),
        height: 216,
        on: on,
        onTap: onTap,
        label: '$name $note',
        child: Stack(
          children: [
            Padding(
              padding: const EdgeInsets.symmetric(horizontal: 22, vertical: 20),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  Padding(
                    padding: EdgeInsets.only(right: missing || more ? 26 : 0),
                    child: ConstrainedBox(
                      constraints: const BoxConstraints(maxHeight: 80),
                      child: FitText(name, size: 34, lines: 2, height: 1.16),
                    ),
                  ),
                  if (note.isNotEmpty)
                    Padding(
                      padding: const EdgeInsets.only(top: 4),
                      child: FitText(
                        note,
                        size: 20,
                        height: 1.12,
                        opacity: .75,
                      ),
                    ),
                  const SizedBox(height: 6),
                  Expanded(
                    child: Align(
                      alignment: Alignment.bottomLeft,
                      child: FitText(
                        describe(text, option),
                        size: 18,
                        lines: null,
                        height: 1.28,
                        opacity: .8,
                      ),
                    ),
                  ),
                ],
              ),
            ),
            if (missing || more)
              Positioned(
                right: 16,
                top: 18,
                child: DrawnIcon(
                  missing ? Drawn.key : Drawn.pen,
                  size: 22,
                  color: on ? null : tones.skin,
                ),
              ),
          ],
        ),
      ),
    );
  }
}

class _SmallKey extends StatelessWidget {
  const _SmallKey({
    required this.option,
    required this.on,
    required this.onTap,
  });

  final Option option;
  final bool on;
  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) {
    final text = context.app.text;
    final tones = Tones.of(context);
    final (name, note) = splitNote(text.option(option));
    final about = describe(text, option);
    final second = [note, about].where((part) => part.isNotEmpty).join(' ');
    final missing = lacksKey(option);
    final edit =
        on &&
        const {
          'custom_offline',
          'custom_realtime',
          'local_llm',
        }.contains(option.value);
    final key = Slab(
      kind: keyKind(context, depth: Depth.key, strong: true, calm: true),
      on: on,
      onTap: onTap,
      label: '$name $second',
      child: Stack(
        alignment: Alignment.centerLeft,
        children: [
          ConstrainedBox(
            constraints: BoxConstraints(
              minWidth: double.infinity,
              minHeight: about.isEmpty ? 70 : 96,
            ),
            child: Padding(
              padding: EdgeInsets.only(
                left: 18,
                right: missing || edit ? 42 : 18,
                top: 10,
                bottom: 10,
              ),
              child: Column(
                mainAxisSize: MainAxisSize.min,
                mainAxisAlignment: MainAxisAlignment.center,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  FitText(
                    name,
                    size: 21,
                    lines: second.isEmpty ? 2 : 1,
                    height: 1.16,
                  ),
                  if (second.isNotEmpty)
                    Padding(
                      padding: EdgeInsets.only(top: about.isEmpty ? 0 : 3),
                      child: FitText(
                        second,
                        size: 17,
                        lines: about.isEmpty ? 1 : null,
                        height: 1.25,
                        opacity: .72,
                      ),
                    ),
                ],
              ),
            ),
          ),
          if (missing || edit)
            Positioned(
              right: 16,
              top: 18,
              child: DrawnIcon(
                missing ? Drawn.key : Drawn.pen,
                size: 22,
                color: on ? null : tones.skin,
              ),
            ),
        ],
      ),
    );
    return Padding(
      padding: const EdgeInsets.only(bottom: 21),
      child: Enter(
        kind: EnterKind.key,
        child: Dim(dim: !option.selectable, child: key),
      ),
    );
  }
}
