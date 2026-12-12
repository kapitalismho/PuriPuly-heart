import 'package:flet/flet.dart';
import 'package:flet/src/controls/scroll_notification_control.dart';
import 'package:flet/src/controls/scrollable_control.dart';
import 'package:flet/src/utils/keys.dart';
import 'package:flutter/rendering.dart' show ScrollDirection;
import 'package:flutter/widgets.dart';
import 'package:flutter_smooth_wheel_scroll/flutter_smooth_wheel_scroll.dart';

import 'caption_column.dart';
import 'reading_text.dart';

const _wheelMotion = WheelMotion.spring(duration: Duration(milliseconds: 150), bounce: 0);
final _followDefault = ImplicitAnimationDetails(
  duration: Duration(milliseconds: 240),
  curve: Curves.easeOutCubic,
);
const _followSlack = 24.0;

class Extension extends FletExtension {
  @override
  Widget? createWidget(Key? key, Control control) => switch (control.type) {
    'PuriScrollView' => PuriScrollViewControl(key: key, control: control),
    'PuriListView' => PuriListViewControl(key: key, control: control),
    'PuriReadingText' => ReadingTextControl(key: key, control: control),
    'PuriCaptionSlot' => CaptionSlotControl(key: key, control: control),
    'PuriCaptionColumn' => CaptionColumnControl(key: key, control: control),
    _ => null,
  };
}

class PuriScrollViewControl extends StatefulWidget {
  const PuriScrollViewControl({super.key, required this.control});

  final Control control;

  @override
  State<PuriScrollViewControl> createState() => _PuriScrollViewControlState();
}

class _PuriScrollViewControlState extends State<PuriScrollViewControl> {
  final _controller = SmoothScrollController(motion: _wheelMotion);
  bool _follow = false;
  bool _followQueued = false;
  bool _pinned = true;
  bool _readerActive = false;
  bool _readerTowardEnd = false;
  double? _followTarget;
  ImplicitAnimationDetails _followAnimation = _followDefault;

  void _scheduleFollowEnd() {
    if (!_pinned || _readerActive || _followQueued) return;
    _followQueued = true;
    final binding = WidgetsBinding.instance;
    binding.addPostFrameCallback((_) {
      _followQueued = false;
      if (!mounted || !_follow || !_pinned || _readerActive ||
          !_controller.hasClients) {
        return;
      }
      final position = _controller.position;
      final target = position.maxScrollExtent;
      if (target == position.pixels ||
          target == _followTarget && position.isScrollingNotifier.value) {
        return;
      }
      _followTarget = target;
      final animation = _followAnimation;
      if (animation.duration == Duration.zero) {
        position.jumpTo(target);
      } else {
        position.animateTo(target, duration: animation.duration, curve: animation.curve);
      }
    });
    binding.ensureVisualUpdate();
  }

  bool _observeScroll(ScrollNotification notification) {
    if (notification.depth != 0) return false;
    if (notification is ScrollStartNotification && notification.dragDetails != null) {
      _readerActive = true;
    } else if (notification is UserScrollNotification &&
        notification.direction != ScrollDirection.idle) {
      _readerActive = true;
      _pinned = false;
      _followTarget = null;
      _readerTowardEnd = notification.direction == ScrollDirection.reverse;
    } else if (notification is ScrollEndNotification && _readerActive) {
      _readerActive = false;
      final metrics = notification.metrics;
      if (_readerTowardEnd && metrics.maxScrollExtent - metrics.pixels <= _followSlack) {
        _pinned = true;
      }
      _readerTowardEnd = false;
    }
    return false;
  }

  bool _observeMetrics(ScrollMetricsNotification notification) {
    if (notification.depth == 0) _scheduleFollowEnd();
    return false;
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final control = widget.control;
    final follow = control.getBool('follow_to_end', false)!;
    if (follow != _follow) {
      _follow = follow;
      _pinned = true;
      _readerActive = false;
      _readerTowardEnd = false;
      _followTarget = null;
      if (follow) _scheduleFollowEnd();
    }
    if (follow) {
      _followAnimation =
          control.getAnimation('auto_scroll_animation', _followDefault)!;
    }

    Widget viewport = SingleChildScrollView(
      controller: _controller,
      reverse: control.getBool('reverse', false) ?? false,
      child: control.buildWidget('content'),
    );
    viewport = _wrapViewport(control, _controller, viewport);
    if (follow) {
      viewport = NotificationListener<ScrollMetricsNotification>(
        onNotification: _observeMetrics,
        child: NotificationListener<ScrollNotification>(
          onNotification: _observeScroll,
          child: viewport,
        ),
      );
    }
    return LayoutControl(control: control, child: viewport);
  }
}

class PuriListViewControl extends StatefulWidget {
  const PuriListViewControl({super.key, required this.control});

  final Control control;

  @override
  State<PuriListViewControl> createState() => _PuriListViewControlState();
}

class _PuriListViewControlState extends State<PuriListViewControl> {
  final _controller = SmoothScrollController(motion: _wheelMotion);

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final control = widget.control;
    final controls = control.children('controls');
    final spacing = control.getDouble('spacing', 0)!;
    final padding = control.getPadding('padding');
    Widget item(BuildContext context, int index) {
      final child = controls[index];
      return ControlWidget(
        key: ValueKey(child.getKey('key')?.value ?? child.id),
        control: child,
      );
    }

    final viewport = spacing > 0
        ? ListView.separated(
            controller: _controller,
            padding: padding,
            itemBuilder: item,
            itemCount: controls.length,
            separatorBuilder: (_, _) => SizedBox(height: spacing),
          )
        : ListView.builder(
            controller: _controller,
            padding: padding,
            itemBuilder: item,
            itemCount: controls.length,
          );
    return LayoutControl(
      control: control,
      child: _wrapViewport(control, _controller, viewport),
    );
  }
}

Widget _wrapViewport(Control control, ScrollController controller, Widget child) {
  final viewport = ScrollableControl(
    control: control,
    child: child,
    scrollDirection: Axis.vertical,
    scrollController: controller,
  );
  return control.hasEventHandler('scroll')
      ? ScrollNotificationControl(control: control, child: viewport)
      : viewport;
}
