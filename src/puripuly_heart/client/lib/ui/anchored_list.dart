import 'package:flutter/rendering.dart';
import 'package:flutter/widgets.dart';

import 'glide.dart';

class AnchoredList extends StatefulWidget {
  const AnchoredList({
    super.key,
    required this.ids,
    required this.builder,
    this.onReached,
    this.gap = 0,
    this.padding = EdgeInsets.zero,
  });

  final List<String> ids;
  final Widget Function(BuildContext context, String id) builder;
  final void Function({required bool newest, required bool oldest})? onReached;
  final double gap;
  final EdgeInsets padding;

  @override
  State<AnchoredList> createState() => _AnchoredListState();
}

class _AnchoredListState extends State<AnchoredList> {
  final _older = GlobalKey();
  final _newer = GlobalKey();
  final _controller = GlideController();
  String? _anchor;
  int _split = 0;
  bool _due = false;

  GlidePosition get _position => _controller.position as GlidePosition;

  bool get _resting => _position.pixels <= _position.minScrollExtent + 1;

  @override
  void initState() {
    super.initState();
    _split = widget.ids.length;
  }

  @override
  void didUpdateWidget(AnchoredList old) {
    super.didUpdateWidget(old);
    final anchor = _anchor;
    if (anchor != null && !widget.ids.contains(anchor)) {
      final left = widget.ids.toSet();
      _anchor = old.ids
          .skip(old.ids.lastIndexOf(anchor) + 1)
          .where(left.contains)
          .firstOrNull;
    }
    _place();
  }

  void _place() => _split = switch (_anchor) {
    null => widget.ids.length,
    final anchor => widget.ids.lastIndexOf(anchor),
  };

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  bool _scrolled(ScrollNotification notification) {
    widget.onReached?.call(
      newest: _resting,
      oldest: _position.pixels >= _position.maxScrollExtent - 1,
    );
    if (!_due &&
        (notification is ScrollEndNotification ||
            _anchor == null && !_resting)) {
      _due = true;
      WidgetsBinding.instance
        ..addPostFrameCallback((_) => _settle())
        ..ensureVisualUpdate();
    }
    return false;
  }

  void _settle() {
    _due = false;
    if (!mounted || !_controller.hasClients) {
      return;
    }
    final position = _position;
    final String? anchor;
    final double line;
    if (_resting) {
      if (position.isScrollingNotifier.value) {
        return;
      }
      (anchor, line) = (null, position.minScrollExtent);
    } else {
      (anchor, line) = _lowest(position.pixels);
    }
    if (anchor == _anchor || line.isInfinite) {
      return;
    }
    setState(() {
      _anchor = anchor;
      _place();
    });
    position.rebase(-line);
  }

  (String?, double) _lowest(double edge) {
    String? id;
    var line = double.infinity;
    void look(
      GlobalKey key,
      (String, double) Function(int index, double near, double far) at,
    ) {
      final padding =
          key.currentContext!.findRenderObject()! as RenderSliverPadding;
      final list = padding.child! as RenderSliverMultiBoxAdaptor;
      for (var row = list.firstChild; row != null; row = list.childAfter(row)) {
        final near = list.childScrollOffset(row)!;
        final (name, top) = at(list.indexOf(row), near, near + row.size.height);
        if (top > edge && top < line) {
          (id, line) = (name, top);
        }
      }
    }

    look(_newer, (index, near, far) => (widget.ids[_split + index], -near));
    look(_older, (index, near, far) => (widget.ids[_split - 1 - index], far));
    return (id, line);
  }

  @override
  Widget build(BuildContext context) {
    final ids = widget.ids;
    final split = _split;
    final padding = widget.padding;
    int upward(int index) => split - 1 - index;
    Widget list(
      int count,
      int Function(int index) at,
      int Function(int place) child,
    ) => SliverList.builder(
      key: ValueKey(_anchor),
      itemCount: count,
      findChildIndexCallback: (key) {
        final index = child(ids.lastIndexOf((key as ValueKey<String>).value));
        return index >= 0 && index < count ? index : null;
      },
      itemBuilder: (context, index) {
        final id = ids[at(index)];
        return Padding(
          key: ValueKey(id),
          padding: EdgeInsets.only(
            top: widget.gap,
            bottom: id == ids.last ? padding.bottom : 0,
          ),
          child: widget.builder(context, id),
        );
      },
    );
    final sides = EdgeInsets.only(left: padding.left, right: padding.right);
    return NotificationListener<ScrollNotification>(
      onNotification: _scrolled,
      child: ScrollConfiguration(
        behavior: const PlainScroll(),
        child: CustomScrollView(
          controller: _controller,
          reverse: true,
          center: _older,
          slivers: [
            SliverPadding(
              key: _newer,
              padding: sides,
              sliver: list(
                ids.length - split,
                (index) => split + index,
                (place) => place - split,
              ),
            ),
            SliverPadding(
              key: _older,
              padding: sides.copyWith(top: padding.top),
              sliver: list(split, upward, upward),
            ),
          ],
        ),
      ),
    );
  }
}
