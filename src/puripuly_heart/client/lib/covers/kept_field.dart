import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../core/protocol.dart';
import '../ui/fit_text.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/slab.dart';
import '../ui/spoken_text.dart';
import '../ui/tokens.dart';
import 'asking.dart';

const hiddenKey = '••••••••••••';

Future<String?> revealKey(AppModel app, String credential) async {
  final reply = await app.core.run(
    CredentialsRevealCommand(credential: credential),
  );
  return app.report(reply) ? reply.result!['value']! as String : null;
}

class KeyText extends StatefulWidget {
  KeyText(
    this.value, {
    required this.size,
    required this.height,
    this.lines,
    this.color,
  }) : super(key: ValueKey(value));

  final String value;
  final double size;
  final double height;
  final int? lines;
  final Color? color;

  @override
  State<KeyText> createState() => _KeyTextState();
}

class _KeyTextState extends State<KeyText> {
  late final _app = context.app;
  bool _picked = false;

  void _pick(String? text, VoidCallback clear) {
    final picked = text?.replaceAll('\u200B', '');
    _picked = picked != null && picked.isNotEmpty;
    _app.pick(picked, clear, secret: true);
  }

  @override
  void dispose() {
    if (_picked) {
      _pick(null, () {});
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final words = widget.value.characters.join('\u200B');
    final style = DefaultTextStyle.of(context).style.copyWith(
      color: widget.color ?? Ink.of(context),
      height: widget.height,
    );
    return PickableText(
      onPicked: _pick,
      child: LayoutBuilder(
        builder: (context, box) => Text(
          words,
          style: style.copyWith(
            fontSize: fittedSize(
              (size) => TextSpan(
                text: words,
                style: style.copyWith(fontSize: size),
              ),
              from: widget.size,
              maxWidth: box.maxWidth,
              maxHeight: box.maxHeight,
              lines: widget.lines,
            ),
          ),
          textWidthBasis: TextWidthBasis.longestLine,
          semanticsLabel: widget.value,
        ),
      ),
    );
  }
}

class RevealEye extends StatefulWidget {
  const RevealEye({
    super.key,
    required this.open,
    required this.onTap,
    this.size = 28,
    this.color,
  });

  final bool open;
  final VoidCallback onTap;
  final double size;
  final Color? color;

  @override
  State<RevealEye> createState() => _RevealEyeState();
}

class _RevealEyeState extends State<RevealEye>
    with SingleTickerProviderStateMixin {
  late final _pop = AnimationController(
    vsync: this,
    duration: const Duration(milliseconds: 180),
    value: 1,
  );
  late final _scale = _pop.drive(
    Tween(begin: .84, end: 1.0).chain(CurveTween(curve: Curve$.back)),
  );

  @override
  void didUpdateWidget(RevealEye old) {
    super.didUpdateWidget(old);
    if (old.open != widget.open) {
      _pop.forward(from: 0);
    }
  }

  @override
  void dispose() {
    _pop.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => WordButton(
    label: context.app.text(
      widget.open ? 'api_key.action.hide' : 'api_key.action.reveal',
    ),
    ink: widget.color ?? Tones.of(context).skin,
    hoverInk: widget.color,
    onTap: widget.onTap,
    builder: (context, hover, down) => ScaleTransition(
      scale: _scale,
      child: Padding(
        padding: const EdgeInsets.all(8),
        child: Glyph(
          widget.open ? Icons$.visible : Icons$.hidden,
          size: widget.size,
        ),
      ),
    ),
  );
}

class KeptField extends StatefulWidget {
  const KeptField({
    super.key,
    required this.label,
    required this.controller,
    required this.kept,
    required this.onDelete,
    required this.onSubmitted,
    this.onReveal,
    this.onLeft,
    this.focusNode,
    this.obscure = false,
    this.multiline = false,
    this.maxLength,
  });

  final String label;
  final TextEditingController controller;
  final FocusNode? focusNode;
  final bool kept;
  final VoidCallback onDelete;
  final ValueChanged<String> onSubmitted;
  final Future<String?> Function()? onReveal;
  final ValueChanged<String>? onLeft;
  final bool obscure;
  final bool multiline;
  final int? maxLength;

  @override
  State<KeptField> createState() => _KeptFieldState();
}

class _KeptFieldState extends State<KeptField> {
  late final _asking = Asking(() => setState(() {}));
  bool _open = false;
  bool _fetching = false;
  String? _value;

  @override
  void initState() {
    super.initState();
    widget.controller.addListener(_typed);
  }

  @override
  void didUpdateWidget(KeptField old) {
    super.didUpdateWidget(old);
    if (!widget.kept) {
      _value = null;
    }
    unawaited(_fetch());
  }

  @override
  void dispose() {
    widget.controller.removeListener(_typed);
    _asking.dispose();
    super.dispose();
  }

  void _typed() {
    if (widget.controller.text.isNotEmpty) {
      _value = null;
    }
    unawaited(_fetch());
  }

  void _look() {
    setState(() {
      _open = !_open;
      _value = null;
    });
    unawaited(_fetch());
  }

  Future<void> _fetch() async {
    final reveal = widget.onReveal;
    if (!_open ||
        _fetching ||
        _value != null ||
        reveal == null ||
        !widget.kept ||
        widget.controller.text.isNotEmpty) {
      return;
    }
    _fetching = true;
    final value = await reveal();
    _fetching = false;
    if (mounted) {
      setState(() {
        _open = _open && value != null;
        _value = _open ? value : null;
      });
    }
  }

  @override
  Widget build(BuildContext context) {
    final asking = _asking.about(this);
    void delete() => _asking.press(this, widget.onDelete);
    final value = _value;
    return Stack(
      children: [
        LabelField(
          label: widget.label,
          controller: widget.controller,
          focusNode: widget.focusNode,
          obscure: widget.obscure && !_open,
          stored: !widget.kept
              ? null
              : asking
              ? ''
              : value == null
              ? hiddenKey
              : '',
          shown: asking || value == null
              ? null
              : KeyText(
                  value,
                  size: 27,
                  height: 1.15,
                  color: Tones.of(context).on,
                ),
          multiline: widget.multiline,
          height: widget.multiline ? null : 108,
          maxLength: widget.maxLength,
          onSubmitted: widget.onSubmitted,
          onLeft: widget.onLeft,
          trailing: asking || !(widget.obscure || widget.kept)
              ? null
              : Row(
                  mainAxisSize: MainAxisSize.min,
                  spacing: 10,
                  children: [
                    if (widget.obscure) RevealEye(open: _open, onTap: _look),
                    if (widget.kept)
                      WordButton(
                        label: context.app.text('model_assets.action.delete'),
                        onTap: delete,
                        builder: (context, hover, down) =>
                            const DrawnIcon(Drawn.cross, size: 30),
                      ),
                  ],
                ),
        ),
        if (asking)
          Positioned(
            left: 30,
            right: 26,
            top: 46,
            height: 46,
            child: Align(
              alignment: Alignment.centerRight,
              child: FlatWord(
                context.app.text('model_assets.action.delete_confirm'),
                onTap: delete,
              ),
            ),
          ),
      ],
    );
  }
}
