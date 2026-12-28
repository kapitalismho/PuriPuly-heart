import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../core/protocol.dart';
import '../core/tinyasr.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/glide.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/tokens.dart';
import 'asking.dart';
import 'engine_cover.dart';

String fileSize(int bytes) {
  final megabytes = bytes / (1 << 20);
  return megabytes >= 1024
      ? '${(megabytes / 1024).toStringAsFixed(1)} GB'
      : '${megabytes.toStringAsFixed(1)} MB';
}

String modelName(ModelEntry model) => model.name.replaceFirst(_build, '');

final _build = RegExp(r'\s(?:Q\d\S*|QAT\s.*)$');

final class ModelsCover extends CoverPage {
  ModelsCover({this.model});

  final String? model;

  @override
  String get name => 'models';

  @override
  Widget build(BuildContext context) => _ModelsSheet(first: model);
}

class _ModelsSheet extends StatefulWidget {
  const _ModelsSheet({this.first});

  final String? first;

  @override
  State<_ModelsSheet> createState() => _ModelsSheetState();
}

class _ModelsSheetState extends State<_ModelsSheet> {
  late String? _open = widget.first;
  late final _asking = Asking(() => setState(() {}));
  final _search = TextEditingController();
  final _tinySectionKey = GlobalKey();
  bool _scrolledToInitial = false;

  @override
  void initState() {
    super.initState();
    unawaited(context.app.core.run(const ModelsRefreshCommand()));
    if (widget.first != null && isTinyAsrModelId(widget.first!)) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (!mounted || _scrolledToInitial) {
          return;
        }
        final target = _tinySectionKey.currentContext;
        if (target != null) {
          _scrolledToInitial = true;
          unawaited(
            Scrollable.ensureVisible(
              target,
              duration: const Duration(milliseconds: 220),
              alignment: 0.0,
            ),
          );
        }
      });
    }
  }

  @override
  void dispose() {
    _search.dispose();
    _asking.dispose();
    super.dispose();
  }

  Future<void> _import(AppModel app, ModelEntry model) async {
    final folder = await app.window.pickFolder(
      app.text('model_assets.action.import'),
    );
    if (folder != null && folder.isNotEmpty) {
      await app.run(ModelsImportCommand(model: model.id, directory: folder));
    }
  }

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    final text = app.text;
    return Stack(
      fit: StackFit.expand,
      children: [
        SheetTop(
          child: ValueListenableBuilder(
            valueListenable: app.core.models,
            builder: (context, models, _) {
              final message = _message(app, models);
              final usedBytes = (models?.entries ?? const <ModelEntry>[])
                  .where((model) => model.status == 'installed')
                  .fold<int>(0, (sum, model) => sum + model.sizeBytes);
              final summary = message.isNotEmpty
                  ? message
                  : text('model_assets.disk_usage', {
                      'size': fileSize(usedBytes),
                    });
              return Row(
                spacing: 48,
                children: [
                  Flexible(
                    child: FitText(
                      text('settings.model_assets'),
                      size: 44,
                      height: 1.3,
                    ),
                  ),
                  if (summary.isNotEmpty)
                    Expanded(
                      child: FitText(
                        summary,
                        size: 22,
                        lines: 2,
                        height: 1.25,
                        align: TextAlign.right,
                        color: message.isNotEmpty
                            ? Tones.of(context).primary
                            : Tones.of(context).label,
                      ),
                    ),
                ],
              );
            },
          ),
        ),
        SheetBody(
          bottom: 0,
          child: ValueListenableBuilder(
            valueListenable: app.core.models,
            builder: (context, models, _) {
              final entries = models?.entries ?? const <ModelEntry>[];
              final core = [
                for (final model in entries)
                  if (!isTinyAsrModelId(model.id)) model,
              ];
              final tinyAll = [
                for (final model in entries)
                  if (isTinyAsrModelId(model.id)) model,
              ];
              final query = _search.text;
              final tiny = [
                for (final model in tinyAll)
                  if (matchesTinyAsrQuery(model, text, query))
                    model,
              ];
              final tinyInstalled = tinyAll
                  .where((model) => model.status == 'installed')
                  .toList();
              final tinyBytes = tinyInstalled.fold<int>(
                0,
                (sum, model) => sum + model.sizeBytes,
              );
              final tinyHeader = tinyAll.isEmpty
                  ? ''
                  : '${text('model_assets.section.tinyasr')} · '
                        '${tinyInstalled.length}/${tinyAll.length} · '
                        '${fileSize(tinyBytes)}';
              return Glide(
                builder: (context, controller) => SingleChildScrollView(
                  controller: controller,
                  padding: const EdgeInsets.only(bottom: 36),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      if (core.isNotEmpty) ...[
                        SheetHeading(text('model_assets.section.core')),
                        for (final model in core) ...[
                          _row(app, model),
                          const SizedBox(height: 14),
                        ],
                      ],
                      if (tinyAll.isNotEmpty) ...[
                        const SizedBox(height: 14),
                        Row(
                          key: _tinySectionKey,
                          crossAxisAlignment: CrossAxisAlignment.center,
                          children: [
                            Expanded(child: SheetHeading(tinyHeader)),
                            const SizedBox(width: 24),
                            SizedBox(
                              width: 340,
                              child: Well(
                                height: 54,
                                padding: const EdgeInsets.fromLTRB(
                                  18,
                                  4,
                                  12,
                                  0,
                                ),
                                child: Row(
                                  children: [
                                    Expanded(
                                      child: Entry(
                                        controller: _search,
                                        size: 21,
                                        hintSize: 20,
                                        hint: text(
                                          'model_assets.search_placeholder',
                                        ),
                                        onChanged: (_) => setState(() {
                                          _open = null;
                                        }),
                                      ),
                                    ),
                                    if (_search.text.isNotEmpty)
                                      WordButton(
                                        label: text('model_assets.action.cancel'),
                                        onTap: () {
                                          _search.clear();
                                          setState(() {});
                                        },
                                        builder: (context, hover, down) =>
                                            const DrawnIcon(
                                              Drawn.cross,
                                              size: 22,
                                            ),
                                      ),
                                  ],
                                ),
                              ),
                            ),
                          ],
                        ),
                        const SizedBox(height: 12),
                        for (final model in tiny) ...[
                          _row(app, model),
                          const SizedBox(height: 14),
                        ],
                      ],
                    ],
                  ),
                ),
              );
            },
          ),
        ),
      ],
    );
  }

  String _message(AppModel app, ModelsState? models) {
    final open = models?.entries
        .where((model) => model.id == _open)
        .firstOrNull;
    final failure = open == null
        ? models?.entries.map((model) => model.failure).nonNulls.firstOrNull
        : open.failure;
    if (failure != null) {
      return app.text.message(failure);
    }
    final about = open?.description;
    return about == null ? '' : app.text.message(about);
  }

  Widget _row(AppModel app, ModelEntry model) {
    final text = app.text;
    final tones = Tones.of(context);
    final installed = model.status == 'installed';
    final percent = model.progressPercent;
    final working =
        percent != null ||
        const {'downloading', 'importing', 'deleting'}.contains(model.status);
    final open = _open == model.id && !working;
    final size = fileSize(model.sizeBytes);
    final missing = !installed && !working;
    final damaged = model.status == 'invalid';
    final repairLabel = text('model_assets.action.repair');
    return Enter(
      kind: EnterKind.line,
      child: SizedBox(
        height: 47,
        child: Row(
          children: [
            Expanded(
              child: Align(
                alignment: Alignment.centerLeft,
                child: WordButton(
                  ink: installed || working ? tones.on : tones.label,
                  label: model.name,
                  onTap: working
                      ? null
                      : () {
                          _asking.stop();
                          setState(() => _open = open ? null : model.id);
                        },
                  builder: (context, hover, down) => _Grow(
                    share: installed ? 1 : (percent ?? 0) / 100,
                    child: FitText(
                      modelName(model),
                      size: 33,
                      lines: open ? 2 : 1,
                      height: 1.15,
                    ),
                  ),
                ),
              ),
            ),
            const SizedBox(width: 28),
            if (working) ...[
              FitText(
                text('model_assets.status.${model.status}', {
                  'percent': percent ?? 0,
                }),
                size: 27,
                color: tones.primary,
              ),
              if (model.canCancel) ...[
                const SizedBox(width: 24),
                SizedBox(
                  width: 180,
                  child: _small(
                    text('model_assets.action.cancel'),
                    () => app.run(ModelsCancelCommand(model: model.id)),
                  ),
                ),
              ],
            ] else if (open) ...[
              if (model.canImport)
                _wide(
                  text('model_assets.action.import'),
                  () => _import(app, model),
                ),
              if (model.canDownload)
                _wide(
                  damaged
                      ? '$repairLabel $size'
                      : installed
                      ? text('model_assets.action.redownload')
                      : '${text('model_assets.action.download')} $size',
                  () => app.run(ModelsDownloadCommand(model: model.id)),
                  tone: damaged ? KeyTone.warn : KeyTone.normal,
                ),
              if (model.canDelete)
                _wide(
                  text(
                    _asking.about(model.id)
                        ? 'model_assets.action.delete_confirm'
                        : 'model_assets.action.delete',
                  ),
                  () => _asking.press(
                    model.id,
                    () => app.run(ModelsDeleteCommand(model: model.id)),
                  ),
                ),
            ] else if (missing) ...[
              if (damaged) ...[
                FitText(
                  text('model_assets.status.invalid'),
                  size: 27,
                  color: tones.primary,
                ),
                const SizedBox(width: 28),
              ],
              SizedBox(
                width: 270,
                child: _small(
                  damaged
                      ? '$repairLabel $size'
                      : '${text('model_assets.action.download')} $size',
                  model.canDownload
                      ? () => app.run(ModelsDownloadCommand(model: model.id))
                      : null,
                  tone: damaged ? KeyTone.warn : KeyTone.normal,
                ),
              ),
            ] else
              FlatWord(size, onTap: () => setState(() => _open = model.id)),
          ],
        ),
      ),
    );
  }

  Widget _wide(
    String label,
    VoidCallback onTap, {
    KeyTone tone = KeyTone.normal,
  }) => Padding(
    padding: const EdgeInsets.only(left: 12),
    child: SizedBox(width: 190, child: _small(label, onTap, tone: tone)),
  );

  Widget _small(
    String label,
    VoidCallback? onTap, {
    KeyTone tone = KeyTone.normal,
  }) => KeyCap(
    label,
    size: KeySize.sub,
    tone: tone,
    height: 46,
    textSize: 22,
    enabled: onTap != null,
    onTap: onTap,
  );
}

class _Grow extends StatelessWidget {
  const _Grow({required this.share, required this.child});

  final double share;
  final Widget child;

  @override
  Widget build(BuildContext context) => TweenAnimationBuilder(
    duration: const Duration(milliseconds: 300),
    tween: Tween(end: share),
    child: child,
    builder: (context, value, child) =>
        Mark(share: value, animate: false, child: child!),
  );
}
