import 'package:flutter/rendering.dart';
import 'package:flutter/widgets.dart';

class CaptionFade extends SingleChildRenderObjectWidget {
  const CaptionFade({super.key, required this.opacity, super.child});

  final double opacity;

  @override
  RenderObject createRenderObject(BuildContext context) =>
      _RenderCaptionFade(opacity);

  @override
  void updateRenderObject(BuildContext context, RenderObject renderObject) =>
      (renderObject as _RenderCaptionFade).opacity = opacity;
}

class _RenderCaptionFade extends RenderProxyBox {
  _RenderCaptionFade(this._opacity);

  double _opacity;

  set opacity(double value) {
    if (value == _opacity) {
      return;
    }
    if ((value == 0) != (_opacity == 0)) {
      markNeedsSemanticsUpdate();
    }
    _opacity = value;
    markNeedsPaint();
  }

  @override
  void paint(PaintingContext context, Offset offset) {
    if (_opacity == 0) {
      return;
    }
    super.paint(context, offset);
    if (_opacity < 1) {
      context.canvas.drawRect(
        (offset & size).inflate(1),
        Paint()
          ..blendMode = BlendMode.dstIn
          ..color = Color.from(alpha: _opacity, red: 0, green: 0, blue: 0),
      );
    }
  }

  @override
  void visitChildrenForSemantics(RenderObjectVisitor visitor) {
    if (_opacity > 0) {
      super.visitChildrenForSemantics(visitor);
    }
  }
}
