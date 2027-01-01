import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../core/protocol.dart';
import '../core/search.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/glide.dart';
import '../ui/kit.dart';
import '../ui/list_bar.dart';
import '../ui/tokens.dart';
import 'asking.dart';
import 'search_field.dart';

String fileSize(int bytes) {
  final megabytes = bytes / (1 << 20);
  return megabytes >= 1024
      ? '${(megabytes / 1024).toStringAsFixed(1)} GB'
      : '${megabytes.toStringAsFixed(1)} MB';
}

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
  static const _step = 61.0;

  late String? _open = widget.first;
  late final _asking = Asking(() => setState(() {}));
  final _search = TextEditingController();

  @override
  void initState() {
    super.initState();
    unawaited(context.app.core.run(const ModelsRefreshCommand()));
  }

  @override
  void dispose() {
    _search.dispose();
    _asking.dispose();
    super.dispose();
  }

  Future<void> _import(AppModel app, ModelEntry model) async {
    if (app.panel) {
      app.say('steamvr.folder');
      return;
    }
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
                  if (message.isNotEmpty)
                    Expanded(
                      child: FitText(
                        message,
                        size: 22,
                        lines: 2,
                        height: 1.25,
                        align: TextAlign.right,
                        color: Tones.of(context).primary,
                      ),
                    ),
                ],
              );
            },
          ),
        ),
        SheetBody(
          bottom: 0,
          left: sheetLeft - 12,
          right: 58 - ListBar.width,
          child: ValueListenableBuilder(
            valueListenable: app.core.models,
            builder: (context, models, _) {
              if (models == null) {
                return const SizedBox();
              }
              final entries = models.entries;
              final shown = modelsMatching(text, entries, _search.text);
              final at = entries.indexWhere(
                (model) => model.id == widget.first,
              );
              final top = math.max(0, math.min(at - 4, entries.length - 9));
              return Glide(
                start: top * _step,
                builder: (context, controller) => Column(
                  children: [
                    Padding(
                      padding: const EdgeInsets.only(
                        left: 12,
                        right: 6 + ListBar.width,
                      ),
                      child: SearchField(
                        label: text('model_assets.search_placeholder'),
                        controller: _search,
                        onChanged: (_) {
                          _asking.stop();
                          controller.jumpTo(0);
                          setState(() => _open = null);
                        },
                      ),
                    ),
                    const SizedBox(height: 24),
                    Expanded(
                      child: ListBar(
                        controller: controller,
                        child: ListView.builder(
                          controller: controller,
                          padding: const EdgeInsets.fromLTRB(
                            12,
                            12,
                            6 + ListBar.width,
                            40,
                          ),
                          itemExtent: _step,
                          itemCount: shown.length,
                          itemBuilder: (context, index) => Align(
                            key: ValueKey(shown[index].id),
                            alignment: Alignment.topCenter,
                            child: _row(app, shown[index]),
                          ),
                        ),
                      ),
                    ),
                  ],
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
    final name = modelName(text, model);
    final installed = model.status == 'installed';
    final percent = model.progressPercent;
    final working =
        percent != null ||
        const {'downloading', 'importing', 'deleting'}.contains(model.status);
    final open = _open == model.id && !working;
    final size = fileSize(model.sizeBytes);
    final missing = !installed && !working;
    final damaged = model.status == 'invalid';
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
                  label: name,
                  onTap: working
                      ? null
                      : () {
                          _asking.stop();
                          setState(() => _open = open ? null : model.id);
                        },
                  builder: (context, hover, down) => _Grow(
                    share: installed ? 1 : (percent ?? 0) / 100,
                    child: FitText(
                      name,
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
                  installed
                      ? text('model_assets.action.redownload')
                      : '${text('model_assets.action.download')} $size',
                  () => app.run(ModelsDownloadCommand(model: model.id)),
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
                      ? '${text('model_assets.action.redownload')} $size'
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

  Widget _wide(String label, VoidCallback onTap) => Padding(
    padding: const EdgeInsets.only(left: 12),
    child: SizedBox(width: 190, child: _small(label, onTap)),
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
    duration: Time.enter,
    curve: Curve$.cubic,
    tween: Tween(end: share),
    child: child,
    builder: (context, value, child) =>
        Mark(share: value, animate: false, child: child!),
  );
}
