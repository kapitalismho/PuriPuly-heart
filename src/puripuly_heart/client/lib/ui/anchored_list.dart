import 'package:flutter/widgets.dart';

import 'glide.dart';

class AnchoredList extends StatefulWidget {
  const AnchoredList({
    super.key,
    required this.ids,
    required this.builder,
    this.gap = 0,
    this.padding = EdgeInsets.zero,
  });

  final List<String> ids;
  final Widget Function(BuildContext context, String id) builder;
  final double gap;
  final EdgeInsets padding;

  @override
  State<AnchoredList> createState() => _AnchoredListState();
}

class _AnchoredListState extends State<AnchoredList> {
  final _center = GlobalKey();
  final _controller = GlideController();
  String? _anchor;

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  bool _scrolled(ScrollNotification notification) {
    final at = notification.metrics;
    final resting = at.pixels <= at.minScrollExtent + 1;
    if (!resting && _anchor == null && widget.ids.isNotEmpty) {
      _anchor = widget.ids.last;
    } else if (resting &&
        _anchor != null &&
        notification is ScrollEndNotification) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted && _controller.hasClients) {
          setState(() => _anchor = null);
          _controller.jumpTo(0);
        }
      });
    }
    return false;
  }

  @override
  Widget build(BuildContext context) {
    final ids = widget.ids;
    final anchor = _anchor;
    final at = anchor == null ? -1 : ids.lastIndexOf(anchor);
    final split = at < 0 ? ids.length : at + 1;
    Widget item(String id) => Padding(
      key: ValueKey(id),
      padding: EdgeInsets.only(top: widget.gap),
      child: widget.builder(context, id),
    );
    return NotificationListener<ScrollNotification>(
      onNotification: _scrolled,
      child: ScrollConfiguration(
        behavior: const PlainScroll(),
        child: CustomScrollView(
          controller: _controller,
          reverse: true,
          center: _center,
          slivers: [
            SliverPadding(
              padding: EdgeInsets.only(
                left: widget.padding.left,
                right: widget.padding.right,
              ),
              sliver: SliverList.builder(
                itemCount: ids.length - split,
                itemBuilder: (context, index) => item(ids[split + index]),
              ),
            ),
            SliverPadding(
              key: _center,
              padding: EdgeInsets.only(
                left: widget.padding.left,
                right: widget.padding.right,
                bottom: widget.padding.bottom,
                top: widget.padding.top,
              ),
              sliver: SliverList.builder(
                itemCount: split,
                itemBuilder: (context, index) => item(ids[split - 1 - index]),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
