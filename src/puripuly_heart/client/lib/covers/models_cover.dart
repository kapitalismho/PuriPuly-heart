import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../core/protocol.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/kit.dart';
import '../ui/tokens.dart';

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
  String? _sure;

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
        SheetTop.words(text('settings.model_assets')),
        SheetBody(
          child: ValueListenableBuilder(
            valueListenable: app.core.models,
            builder: (context, models, _) => Column(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              children: [
                for (final model in models?.entries ?? const <ModelEntry>[])
                  _row(app, model),
                SizedBox(
                  height: 34,
                  child: Align(
                    alignment: Alignment.centerLeft,
                    child: FitText(
                      _message(app, models),
                      size: 24,
                      color: Tones.of(context).primary,
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
      ],
    );
  }

  String _message(AppModel app, ModelsState? models) {
    final open = models?.entries
        .where((model) => model.id == _open)
        .firstOrNull;
    final failure =
        open?.failure ??
        models?.entries
            .map((model) => model.failure)
            .nonNulls
            .firstOrNull;
    if (failure != null) {
      return app.text.message(failure);
    }
    return open?.description == null
        ? ''
        : app.text.message(open!.description!);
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
    return Enter(
      kind: EnterKind.line,
      child: SizedBox(
        height: 57,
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
                      : () => setState(() {
                          _open = open ? null : model.id;
                          _sure = null;
                        }),
                  builder: (context, hover, down) => _Grow(
                    share: installed ? 1 : (percent ?? 0) / 100,
                    child: FitText(modelName(model), size: 33, height: 1.15),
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
                    _sure == model.id
                        ? 'model_assets.action.delete_confirm'
                        : 'model_assets.action.delete',
                  ),
                  () {
                    if (_sure != model.id) {
                      setState(() => _sure = model.id);
                      return;
                    }
                    setState(() => _sure = null);
                    unawaited(app.run(ModelsDeleteCommand(model: model.id)));
                  },
                ),
            ] else if (missing)
              SizedBox(
                width: 270,
                child: _small(
                  model.status == 'invalid'
                      ? '${text('model_assets.action.redownload')} $size'
                      : '${text('model_assets.action.download')} $size',
                  model.canDownload
                      ? () => app.run(ModelsDownloadCommand(model: model.id))
                      : null,
                ),
              )
            else
              FlatWord(
                size,
                onTap: () => setState(() => _open = model.id),
              ),
          ],
        ),
      ),
    );
  }

  Widget _wide(String label, VoidCallback onTap) => Padding(
    padding: const EdgeInsets.only(left: 16),
    child: SizedBox(width: 216, child: _small(label, onTap)),
  );

  Widget _small(String label, VoidCallback? onTap) => KeyCap(
    label,
    size: KeySize.sub,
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
