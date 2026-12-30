import 'dart:async';
import 'dart:math' as math;

import 'package:flutter/gestures.dart';
import 'package:flutter/rendering.dart';
import 'package:flutter/widgets.dart';

import '../app/links.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../app/stage.dart';
import '../captions/annotated_text.dart';
import '../core/protocol.dart';
import '../covers/sign_in_cover.dart';
import '../ui/anchored_list.dart';
import '../ui/fit_text.dart';
import '../ui/fonts.dart';
import '../ui/glide.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';
import '../ui/list_bar.dart';
import '../ui/press.dart';
import '../ui/rise.dart';
import '../ui/slab.dart';
import '../ui/spoken_text.dart';
import '../ui/tokens.dart';
import 'dashboard.dart';

const _left = Rect.fromLTWH(0, 0, 492, 689);
const _cardWidth = 444.0;

class ChatScreen extends StatefulWidget {
  const ChatScreen({super.key});

  @override
  State<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends State<ChatScreen> {
  static const _hints = [
    'display.input_hint',
    'display.input_hint_tip.cloud_stt',
    'display.input_hint_tip.tab_swap',
    'display.input_hint_tip.earmuffs',
    'display.input_hint_tip.puri_help',
  ];
  static final _random = math.Random();
  static int _hint = _random.nextInt(_hints.length);

  late final AppModel _app = context.app;
  final _entry = FocusNode(debugLabel: 'chat entry');
  late Talk _talk = _app.nav.talk;
  late bool _covered;
  ScrollController? _list;

  bool get _carded => _app.core.chat.value?.cards.isNotEmpty ?? false;

  @override
  void initState() {
    super.initState();
    _app.entryFocus = _entry;
    _entry.addListener(_focused);
    _app.core.chat.addListener(_changed);
    _app.nav.addListener(_turned);
    _covered = _carded;
    _nextHint();
    unawaited(_app.core.run(const ChatPrepareCommand()));
  }

  @override
  void dispose() {
    _app.core.chat.removeListener(_changed);
    _app.nav.removeListener(_turned);
    if (_app.entryFocus == _entry) {
      _app.entryFocus = null;
    }
    _entry
      ..removeListener(_focused)
      ..dispose();
    _app
      ..chatGripped = false
      ..typing('');
    super.dispose();
  }

  static void _nextHint() =>
      _hint = (_hint + 1 + _random.nextInt(_hints.length - 1)) % _hints.length;

  void _focused() {
    if (!_entry.hasFocus) {
      _app.typing('');
    }
  }

  void _turned() {
    if (_app.nav.place != Place.chat || _app.nav.talk == _talk) {
      return;
    }
    _app.typing('');
    _nextHint();
    setState(() => _talk = _app.nav.talk);
  }

  void _changed() {
    if (_covered && !_carded) {
      _app.focusEntry();
    }
    _covered = _carded;
  }

  bool get _scrolls {
    final list = _list;
    if (list == null || !list.hasClients) {
      return false;
    }
    final position = list.position;
    return position.maxScrollExtent - position.minScrollExtent > 1;
  }

  void _wheel(PointerSignalEvent event) {
    if (event is PointerScrollEvent && event.scrollDelta.dy != 0 && _scrolls) {
      GestureBinding.instance.pointerSignalResolver.register(
        event,
        (_) => _list!.position.pointerScroll(-event.scrollDelta.dy),
      );
    }
  }

  void _reset() {
    _app.nav.setTalk(Talk.puri);
    unawaited(_app.run(const ChatResetCommand()));
  }

  @override
  Widget build(BuildContext context) {
    final app = _app;
    final tones = Tones.of(context);
    return ListenableBuilder(
      listenable: Listenable.merge([app.core.chat, app.core.catalog]),
      builder: (context, _) {
        final chat = app.core.chat.value;
        final ready = chat?.enabled ?? false;
        final history = _talk == Talk.history;
        final card = history ? null : chat?.cards.firstOrNull;
        final covered = card != null;
        final open = history || ready;
        PanelSpec tile(
          int index,
          String label,
          Widget icon,
          VoidCallback? onTap, {
          bool on = false,
        }) => PanelSpec(
          id: label,
          box: quarters[index],
          child: _Veil(
            hidden: covered,
            dim: onTap == null,
            child: Slab(
              kind: tileKind(context),
              on: on,
              label: label,
              onTap: onTap,
              child: TileFace(icon: icon, label: label),
            ),
          ),
        );
        return Board(
          panels: [
            tile(
              0,
              'NEW',
              const DrawnIcon(Drawn.fresh, size: 80),
              ready ? _reset : null,
            ),
            tile(
              1,
              'PURI',
              const Glyph(Icons$.chat, size: 80),
              () => app.nav.setTalk(Talk.puri),
              on: !history,
            ),
            tile(
              2,
              'FOLDER',
              const DrawnIcon(Drawn.folder, size: 80),
              () => app.openFolder(app.logFolder),
            ),
            tile(
              3,
              'CHAT',
              const DrawnIcon(Drawn.history, size: 80),
              () => app.nav.setTalk(Talk.history),
              on: history,
            ),
            PanelSpec(
              id: 'card',
              box: _left,
              still: true,
              child: IgnorePointer(
                ignoring: !covered,
                child: AnimatedSwitcher(
                  duration: const Duration(milliseconds: 200),
                  child: switch (card) {
                    final card? => ChatCardView(
                      key: ValueKey(switch (card) {
                        ChatReportCard(:final id, :final status) =>
                          '$id:${status.value}',
                        _ => '${card.runtimeType}:${_id(card)}',
                      }),
                      card,
                    ),
                    null => const SizedBox.shrink(key: ValueKey('none')),
                  },
                ),
              ),
            ),
            PanelSpec(
              id: 'talk',
              box: const Rect.fromLTWH(503, 0, 601, 689),
              color: tones.surface,
              clip: true,
              child: Listener(
                behavior: HitTestBehavior.opaque,
                onPointerSignal: _wheel,
                onPointerPanZoomStart: (_) => _app.chatGripped = _scrolls,
                onPointerPanZoomEnd: (_) => _app.chatGripped = false,
                child: Stack(
                  children: [
                    Positioned(
                      left: 0,
                      right: 0,
                      top: 24,
                      bottom: 108,
                      child: AnimatedSwitcher(
                        duration: const Duration(milliseconds: 200),
                        child: history
                            ? _History(onList: (list) => _list = list)
                            : _Puri(onList: (list) => _list = list),
                      ),
                    ),
                    Positioned(
                      left: 24,
                      right: 24,
                      bottom: 24,
                      child: AnimatedOpacity(
                        duration: Time.hover,
                        opacity: open ? 1 : .45,
                        child: IgnorePointer(
                          ignoring: !open,
                          child: Well(
                            height: 66,
                            child: Entry(
                              controller: history
                                  ? app.historyText
                                  : app.chatText,
                              focusNode: _entry,
                              hint: app.text(_hints[_hint]),
                              hintSize: 24,
                              readOnly: !open,
                              onChanged: history ? app.typing : null,
                              onSubmitted: history ? app.submit : app.ask,
                            ),
                          ),
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ],
        );
      },
    );
  }
}

String _id(ChatCard card) => switch (card) {
  ChatKeyEntryCard(:final id) => id,
  ChatChangeCard(:final id) => id,
  ChatReportCard(:final id) => id,
  ChatAccountCard(:final id) => id,
  ChatKeyCard(:final id) => id,
};

class _Veil extends StatelessWidget {
  const _Veil({required this.hidden, required this.dim, required this.child});

  final bool hidden;
  final bool dim;
  final Widget child;

  @override
  Widget build(BuildContext context) => ExcludeFocus(
    excluding: hidden,
    child: IgnorePointer(
      ignoring: hidden || dim,
      child: AnimatedOpacity(
        duration: const Duration(milliseconds: 200),
        opacity: hidden
            ? 0
            : dim
            ? .45
            : 1,
        child: child,
      ),
    ),
  );
}

final class _Line {
  const _Line(
    this.id,
    this.kind,
    this.text, {
    this.archived = false,
    this.busy = false,
  });

  final String id;
  final _LineKind kind;
  final String text;
  final bool archived;
  final bool busy;
}

enum _LineKind { me, puri, status, system }

class _Puri extends StatefulWidget {
  const _Puri({required this.onList});

  final ValueChanged<ScrollController> onList;

  @override
  State<_Puri> createState() => _PuriState();
}

class _PuriState extends State<_Puri> {
  static const _cadence = Duration(milliseconds: 150);

  late final AppModel _app = context.app;
  final _thread = GlobalKey();
  late final _controller = _ReadingController(
    () => _thread.currentContext?.findRenderObject() as RenderFlex?,
    ({required newest, required oldest}) => _app
      ..chatNewest = newest
      ..chatOldest = oldest,
  );
  final _shown = <String, int>{};
  final _spokenAs = <String, String>{};
  final _old = <String>{};
  Timer? _reveal;
  String? _reply;
  bool _first = true;

  @override
  void initState() {
    super.initState();
    widget.onList(_controller);
    _app
      ..chatNewest = true
      ..chatOldest = true;
    _app.core.chat.addListener(_changed);
    _app.core.chatMessages.addListener(_changed);
    _app.core.catalog.addListener(_changed);
    _changed();
    _first = false;
  }

  @override
  void dispose() {
    _app.core.chat.removeListener(_changed);
    _app.core.chatMessages.removeListener(_changed);
    _app.core.catalog.removeListener(_changed);
    _reveal?.cancel();
    _controller.dispose();
    super.dispose();
  }

  void _changed() {
    final chat = _app.core.chat.value;
    final live = chat?.reply;
    for (final message in _app.core.chatMessages.values) {
      if (message.kind != ChatMessageKind.assistant ||
          _shown.containsKey(message.id)) {
        continue;
      }
      final reply = _reply;
      if (_first || message.archived) {
        _shown[message.id] = message.lines.length;
      } else if (reply != null && reply != live?.id) {
        _spokenAs[message.id] = reply;
        _shown[message.id] = _shown.remove(reply) ?? 0;
        _reply = null;
      } else {
        _shown[message.id] = 0;
      }
    }
    if (live != null) {
      _shown.putIfAbsent(live.id, () => _first ? live.lines.length : 0);
      _reply = live.id;
    }
    _next();
    setState(() {});
  }

  void _next() {
    if (_reveal?.isActive ?? false) {
      return;
    }
    if (_revealOne()) {
      _reveal = Timer(_cadence, () {
        if (mounted) {
          setState(_next);
        }
      });
    }
  }

  bool _revealOne() {
    for (final message in _app.core.chatMessages.values) {
      final shown = _shown[message.id];
      if (shown != null && shown < message.lines.length) {
        _shown[message.id] = shown + 1;
        return true;
      }
    }
    final live = _app.core.chat.value?.reply;
    if (live != null && (_shown[live.id] ?? 0) < live.lines.length) {
      _shown[live.id] = (_shown[live.id] ?? 0) + 1;
      return true;
    }
    return false;
  }

  List<_Line> _lines() {
    final text = _app.text;
    final chat = _app.core.chat.value;
    final messages = _app.core.chatMessages.values.toList();
    final lines = <_Line>[];
    void greet(String id, {required bool archived}) {
      for (final part in const ['first', 'second', 'third']) {
        lines.add(
          _Line(
            'greeting:$id:$part',
            _LineKind.puri,
            text('agent_chat.greeting.$part'),
            archived: archived,
          ),
        );
      }
    }

    if (chat == null) {
      return const [];
    }
    if (chat.unavailable case final unavailable? when messages.isEmpty) {
      lines.add(
        _Line('unavailable', _LineKind.puri, text.message(unavailable)),
      );
      return lines;
    }
    final reset = messages.lastIndexWhere(
      (item) => item.kind == ChatMessageKind.reset,
    );
    greet('0', archived: reset >= 0);
    for (final (index, message) in messages.indexed) {
      final archived = message.archived || index < reset;
      if (message.status.isNotEmpty) {
        lines.add(
          _Line(
            'status:${message.id}',
            _LineKind.status,
            message.status.map(text.any).join(' · '),
            archived: archived,
          ),
        );
      }
      switch (message.kind) {
        case ChatMessageKind.user:
          lines.add(
            _Line(
              message.id,
              _LineKind.me,
              message.lines.join('\n'),
              archived: archived,
            ),
          );
        case ChatMessageKind.assistant:
          for (final (at, line)
              in message.lines.take(_shown[message.id] ?? 0).indexed) {
            lines.add(
              _Line(
                '${_said(message.id)}:$at',
                _LineKind.puri,
                line,
                archived: archived,
              ),
            );
          }
        case ChatMessageKind.notice || ChatMessageKind.reset:
          lines.add(
            _Line(
              message.id,
              _LineKind.system,
              message.message == null
                  ? message.lines.join('\n')
                  : text.message(message.message!),
              archived: archived,
            ),
          );
          if (message.kind == ChatMessageKind.reset && message.greets) {
            greet(message.id, archived: index < reset);
          }
      }
    }
    if (chat.unavailable case final unavailable?) {
      lines.add(
        _Line('unavailable', _LineKind.system, text.message(unavailable)),
      );
    }
    if (chat.status case final status?) {
      lines.add(
        _Line(
          'status:live',
          _LineKind.status,
          status.parts.map(text.any).join(' · '),
          busy: status.busy,
        ),
      );
    }
    if (chat.reply case final reply?) {
      for (final (at, line)
          in reply.lines.take(_shown[reply.id] ?? 0).indexed) {
        lines.add(_Line('reply:${reply.id}:$at', _LineKind.puri, line));
      }
    }
    return lines;
  }

  String _said(String message) => switch (_spokenAs[message]) {
    final reply? => 'reply:$reply',
    null => message,
  };

  @override
  Widget build(BuildContext context) {
    final lines = _lines();
    final fresh = <String>{
      for (final line in lines)
        if (!_first && !_old.contains(line.id)) line.id,
    };
    final first = _old.isEmpty;
    _old
      ..clear()
      ..addAll(lines.map((line) => line.id));
    return ListBar(
      controller: _controller,
      child: Align(
        alignment: Alignment.topLeft,
        child: PickableText(
          onPicked: _app.pick,
          child: ScrollConfiguration(
            behavior: const PlainScroll(),
            child: SingleChildScrollView(
              controller: _controller,
              reverse: true,
              padding: const EdgeInsets.symmetric(horizontal: ListBar.width),
              child: RepaintBoundary(
                child: Column(
                  key: _thread,
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    for (final (index, line) in lines.indexed)
                      Rise(
                        key: ValueKey(line.id),
                        animate: !first && fresh.contains(line.id),
                        by: 7,
                        duration: const Duration(milliseconds: 260),
                        curve: Curve$.cubic,
                        child: Padding(
                          padding: EdgeInsets.only(top: index == 0 ? 0 : 10),
                          child: _Said(line),
                        ),
                      ),
                  ],
                ),
              ),
            ),
          ),
        ),
      ),
    );
  }
}

typedef _Reached = void Function({required bool newest, required bool oldest});

class _ReadingController extends GlideController {
  _ReadingController(this.thread, this.onReached);

  final RenderFlex? Function() thread;
  final _Reached onReached;

  @override
  ScrollPosition createScrollPosition(
    ScrollPhysics physics,
    ScrollContext context,
    ScrollPosition? oldPosition,
  ) => _ReadingPosition(
    thread: thread,
    onReached: onReached,
    physics: physics,
    context: context,
    oldPosition: oldPosition,
  );
}

class _ReadingPosition extends GlidePosition {
  _ReadingPosition({
    required this.thread,
    required this.onReached,
    required super.physics,
    required super.context,
    super.oldPosition,
  });

  static const _slack = 4.0;

  final RenderFlex? Function() thread;
  final _Reached onReached;
  RenderBox? _row;
  double _top = 0;
  double _length = 0;
  double _held = 0;

  static double _start(RenderBox row) =>
      (row.parentData! as FlexParentData).offset.dy;

  void _remember() {
    if (!haveDimensions) {
      return;
    }
    final list = thread();
    _held = pixels;
    _length = maxScrollExtent + viewportDimension;
    final edge = _length - pixels;
    var row = list?.lastChild;
    while (row != null && _start(row) >= edge) {
      row = list!.childBefore(row);
    }
    _row = row;
    _top = row == null ? 0 : _length - _start(row);
    onReached(
      newest: math.max(pixels, heading) <= _slack,
      oldest: pixels >= maxScrollExtent - _slack,
    );
  }

  @override
  bool applyContentDimensions(double minScrollExtent, double maxScrollExtent) {
    if (haveDimensions && heading > _slack) {
      final row = _row;
      final length = maxScrollExtent + viewportDimension;
      final grown = row != null && row.parent == thread()
          ? length - _start(row) - _top
          : length - _length;
      final place = (_held + grown).clamp(minScrollExtent, maxScrollExtent);
      shiftBy(place - pixels);
    }
    final applied = super.applyContentDimensions(
      minScrollExtent,
      maxScrollExtent,
    );
    _remember();
    return applied;
  }

  @override
  void notifyListeners() {
    super.notifyListeners();
    _remember();
  }
}

class _Said extends StatelessWidget {
  const _Said(this.line);

  final _Line line;

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    final base = DefaultTextStyle.of(context).style;
    final mine = line.kind == _LineKind.me;
    final said = switch (line.kind) {
      _LineKind.me || _LineKind.puri => Padding(
        padding: EdgeInsets.only(left: mine ? 72 : 0, right: mine ? 0 : 72),
        child: Align(
          alignment: mine ? Alignment.centerRight : Alignment.centerLeft,
          child: DecoratedBox(
            decoration: BoxDecoration(
              color: mine ? tones.container : tones.bg,
              borderRadius: BorderRadius.only(
                topLeft: const Radius.circular(22),
                topRight: const Radius.circular(22),
                bottomRight: Radius.circular(mine ? 8 : 22),
                bottomLeft: Radius.circular(mine ? 22 : 8),
              ),
            ),
            child: Padding(
              padding: const EdgeInsets.fromLTRB(20, 13, 20, 12),
              child: Text(
                keepWords(line.text),
                style: base.copyWith(
                  fontSize: 24,
                  height: 1.3,
                  color: mine ? tones.onContainer : tones.on,
                ),
              ),
            ),
          ),
        ),
      ),
      _LineKind.status || _LineKind.system => Padding(
        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 4),
        child: Row(
          children: [
            if (line.busy) ...[
              Ring(size: 20, stroke: 4, margin: 0, color: tones.primary),
              const SizedBox(width: 10),
            ],
            Expanded(
              child: Text(
                keepWords(line.text),
                textAlign: line.kind == _LineKind.system
                    ? TextAlign.center
                    : TextAlign.start,
                style: base.copyWith(fontSize: 21, color: tones.label),
              ),
            ),
          ],
        ),
      ),
    };
    return AnimatedOpacity(
      duration: const Duration(milliseconds: 200),
      opacity: line.archived ? .35 : 1,
      child: said,
    );
  }
}

class _BackWord extends StatelessWidget {
  const _BackWord({required this.onTap, this.onHover});

  final VoidCallback onTap;
  final ValueChanged<bool>? onHover;

  @override
  Widget build(BuildContext context) => Positioned(
    left: 24,
    top: 24,
    height: 52,
    child: MouseRegion(
      onEnter: (_) => onHover?.call(true),
      onExit: (_) => onHover?.call(false),
      child: WordButton(
        onTap: onTap,
        label: context.app.text('agent_chat.back'),
        ink: Tones.of(context).label,
        builder: (context, hover, down) => Padding(
          padding: const EdgeInsets.symmetric(horizontal: 10),
          child: Center(
            child: FitText(context.app.text('agent_chat.back'), size: 26),
          ),
        ),
      ),
    ),
  );
}

class ChatCardView extends StatefulWidget {
  const ChatCardView(this.card, {super.key});

  final ChatCard card;

  @override
  State<ChatCardView> createState() => _ChatCardViewState();
}

class _ChatCardViewState extends State<ChatCardView> {
  late final AppModel _app = context.app;
  final _key = TextEditingController();
  final _focus = FocusNode();
  final _shake = ValueNotifier(0);
  bool _busy = false;
  bool _left = false;
  bool _over = false;
  bool _overBack = false;

  @override
  void initState() {
    super.initState();
    _focus.addListener(() {
      if (!_focus.hasFocus) {
        unawaited(_enter());
      }
    });
  }

  @override
  void dispose() {
    _key.dispose();
    _focus.dispose();
    _shake.dispose();
    super.dispose();
  }

  Future<void> _run(ClientCommand command) async {
    if (_busy || _left) {
      return;
    }
    setState(() => _busy = true);
    await _app.run(command);
    if (mounted) {
      setState(() => _busy = false);
    }
  }

  Future<void> _dismiss() async {
    if (_left || _busy && widget.card is ChatChangeCard) {
      return;
    }
    _left = true;
    _left = await _app.run(ChatDismissCommand(card: _id(widget.card)));
  }

  Future<bool> _openSetup(String action) async {
    final origin = PressOrigin.current;
    final reply = await _app.core.run(ChatOpenSetupCommand(action: action));
    if (!_app.report(reply, origin: origin) || reply.result == null) {
      return false;
    }
    final setup = SetupResult.fromJson(reply.result!);
    if (setup.url case final url?) {
      _app.open(url);
    } else if (setup.signIn case final name?) {
      final provider = Provider.fromJson(name);
      _app.nav.open(
        SignInCover(provider, translate: provider != Provider.chatgpt),
        origin: origin,
      );
    }
    return true;
  }

  Future<void> _create(String card, String console) async {
    if (await _openSetup(console)) {
      _app.openedKeyCards.add(card);
      if (mounted) {
        setState(() {});
        WidgetsBinding.instance.addPostFrameCallback(
          (_) => _focus.requestFocus(),
        );
      }
    }
  }

  void _leaveEntry(ChatKeyEntryCard card) {
    _key.clear();
    if (card.consoleAction == null) {
      unawaited(_dismiss());
    } else {
      setState(() => _app.openedKeyCards.remove(card.id));
      _app.focusEntry();
    }
  }

  Future<void> _enter() async {
    final value = _key.text.trim();
    final card = widget.card;
    if (value.isEmpty || _busy || _left || card is! ChatKeyEntryCard) {
      return;
    }
    setState(() => _busy = true);
    final reply = await _app.core.run(
      ChatEnterKeyCommand(card: card.id, value: value),
    );
    if (_left) {
      return;
    }
    if (_app.report(reply)) {
      _app.say(
        'snackbar.verification_ok',
        values: {'provider': _provider(card.provider)},
      );
    } else if (mounted) {
      _shake.value++;
      _key.clear();
    }
    if (mounted) {
      setState(() => _busy = false);
    }
  }

  String _provider(String id) => _app.text.has('provider.$id')
      ? _app.text('provider.$id')
      : id == 'chatgpt'
      ? 'ChatGPT'
      : id;

  @override
  Widget build(BuildContext context) {
    final text = _app.text;
    return switch (widget.card) {
      final ChatKeyEntryCard card => AnimatedSwitcher(
        duration: const Duration(milliseconds: 200),
        child: switch (card.consoleAction) {
          final console? when !_app.openedKeyCards.contains(card.id) =>
            KeyedSubtree(
              key: const ValueKey('create'),
              child: _tap(
                onTap: () => _create(card.id, console),
                child: _Pair(
                  label: _provider(card.provider),
                  value: text('agent_chat.key.create'),
                ),
              ),
            ),
          _ => KeyedSubtree(
            key: const ValueKey('enter'),
            child: _panel(onBack: () => _leaveEntry(card), child: _entry(card)),
          ),
        },
      ),
      ChatChangeCard(:final id, :final changes) => _tap(
        onTap: _busy ? null : () => _run(ChatConfirmCommand(card: id)),
        child: _changes(changes),
      ),
      ChatReportCard(:final id, :final status, :final ticket) =>
        switch (status) {
          ChatReportCardStatus.offered => _tap(
            onTap: () => _run(ChatSendReportCommand(card: id)),
            child: _Pair(
              label: text('agent_chat.report.option'),
              value: text('agent_chat.report.send'),
            ),
          ),
          ChatReportCardStatus.sending => _panel(
            child: _Pair(
              label: text('agent_chat.report.option'),
              value: text('agent_chat.report.sending'),
            ),
          ),
          ChatReportCardStatus.failed => _tap(
            onTap: () => _run(ChatSendReportCommand(card: id)),
            child: _Pair(
              label: text('agent_chat.report.failed'),
              value: text('agent_chat.report.retry'),
            ),
          ),
          ChatReportCardStatus.sent => _tap(
            onTap: () => _app.open(contactUrl),
            child: _Pair(
              label: ticket ?? '',
              value: text('agent_chat.report.contact'),
            ),
          ),
        },
      ChatAccountCard(:final id, :final provider, :final action) => _tap(
        onTap: () => _openSetup(id),
        child: _Pair(
          label: _provider(provider),
          value: text(
            action == 'public_usage'
                ? 'agent_chat.account.usage'
                : 'agent_chat.account.login',
          ),
        ),
      ),
      ChatKeyCard(:final id, :final provider) => _tap(
        onTap: () => _openSetup(id),
        child: _Pair(
          label: _provider(provider),
          value: text('agent_chat.key.create'),
        ),
      ),
    };
  }

  Widget _entry(ChatKeyEntryCard card) {
    final tones = Tones.of(context);
    final warn = card.failed && !_busy;
    return Column(
      mainAxisAlignment: MainAxisAlignment.center,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Center(
          child: Mark(
            on: _busy,
            slow: true,
            child: _Small(_app.text('agent_chat.key.label')),
          ),
        ),
        const SizedBox(height: 22),
        ShakeOn(
          signal: _shake,
          child: Well(
            height: 92,
            warn: warn,
            child: Entry(
              controller: _key,
              focusNode: _focus,
              obscure: true,
              readOnly: _busy,
              color: warn ? tones.onWarn : null,
              cursor: warn ? tones.onWarn : null,
              onSubmitted: (_) => _enter(),
            ),
          ),
        ),
      ],
    );
  }

  Widget _changes(List<ChatChange> changes) {
    final text = _app.text;
    final tones = Tones.of(context);
    String join(List<Object> values) => values.map(text.any).join('\u00A0· ');
    final alone = changes.length < 2;
    final size = alone ? 48.0 : 38.0;
    Widget block(ChatChange change) => Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        _Small(text.any(change.label), size: alone ? 30 : 26),
        SizedBox(height: alone ? 18 : 8),
        _Value(change.before.isEmpty ? '—' : join(change.before), size: size),
        SizedBox(height: alone ? 32 : 10),
        InkFade(
          color: _over && !_overBack ? tones.primary : tones.label,
          child: DrawnIcon(Drawn.down, size: alone ? 48 : 36),
        ),
        SizedBox(height: alone ? 32 : 10),
        _Value(join(change.after), size: change.long ? _Value.least : size),
      ],
    );
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        for (final (index, change) in changes.indexed) ...[
          if (index > 0) ...[
            const SizedBox(height: 34),
            ColoredBox(color: tones.edge, child: const SizedBox(height: 2)),
            const SizedBox(height: 34),
          ],
          block(change),
        ],
      ],
    );
  }

  Widget _tap({required VoidCallback? onTap, required Widget child}) => Padding(
    padding: const EdgeInsets.only(bottom: 16),
    child: MouseRegion(
      onEnter: (_) => setState(() => _over = onTap != null),
      onExit: (_) => setState(() => _over = false),
      child: Slab(
        kind: tileKind(context, ink: Tones.of(context).on, hovers: !_overBack),
        onTap: onTap,
        held: onTap == null,
        child: _body(_dismiss, child, quiet: false),
      ),
    ),
  );

  Widget _panel({VoidCallback? onBack, required Widget child}) => DecoratedBox(
    decoration: BoxDecoration(
      color: Tones.of(context).surface,
      borderRadius: BorderRadius.circular(panelRadius),
    ),
    child: _body(onBack ?? _dismiss, child, quiet: true),
  );

  Widget _body(VoidCallback onBack, Widget child, {required bool quiet}) =>
      Stack(
        children: [
          Positioned(
            left: 24,
            right: 24,
            top: 76,
            bottom: 76,
            child: Center(
              child: quiet
                  ? child
                  : FittedBox(
                      fit: BoxFit.scaleDown,
                      child: SizedBox(width: _cardWidth, child: child),
                    ),
            ),
          ),
          _BackWord(
            onTap: onBack,
            onHover: (over) => setState(() => _overBack = over),
          ),
        ],
      );
}

class _Value extends StatelessWidget {
  const _Value(this.text, {required this.size});

  static const least = 24.0;

  final String text;
  final double size;

  @override
  Widget build(BuildContext context) {
    final style = DefaultTextStyle.of(context).style
        .copyWith(color: Ink.of(context), height: 1.2);
    final shown = keepWords(text);
    return Text(
      shown,
      maxLines: 2,
      overflow: TextOverflow.ellipsis,
      textAlign: TextAlign.center,
      style: style.copyWith(
        fontSize: fittedSize(
          (size) => TextSpan(
            text: shown,
            style: style.copyWith(fontSize: size),
          ),
          from: size,
          maxWidth: _cardWidth,
          lines: 2,
          smallest: least,
        ),
      ),
    );
  }
}

class _Small extends StatelessWidget {
  const _Small(this.text, {this.size = 30});

  final String text;
  final double size;

  @override
  Widget build(BuildContext context) => FitText(
    text,
    size: size,
    align: TextAlign.center,
    color: Tones.of(context).label,
  );
}

class _Big extends StatelessWidget {
  const _Big(this.text);

  final String text;

  @override
  Widget build(BuildContext context) =>
      FitText(text, size: 48, lines: 2, height: 1.2, align: TextAlign.center);
}

class _Pair extends StatelessWidget {
  const _Pair({required this.label, required this.value});

  final String label;
  final String value;

  @override
  Widget build(BuildContext context) => Column(
    mainAxisSize: MainAxisSize.min,
    crossAxisAlignment: CrossAxisAlignment.stretch,
    children: [_Small(label), const SizedBox(height: 18), _Big(value)],
  );
}

class _History extends StatefulWidget {
  const _History({required this.onList});

  final ValueChanged<ScrollController> onList;

  @override
  State<_History> createState() => _HistoryState();
}

class _HistoryState extends State<_History> {
  late final AppModel _app = context.app;
  late final _known = _app.core.conversation.ids.toSet();
  final _fresh = <String>{};
  final _controller = GlideController();

  @override
  void initState() {
    super.initState();
    widget.onList(_controller);
    _reached(newest: true, oldest: true);
  }

  @override
  void dispose() {
    _controller.dispose();
    super.dispose();
  }

  void _reached({required bool newest, required bool oldest}) => _app
    ..chatNewest = newest
    ..chatOldest = oldest;

  void _meet(List<String> ids) {
    _fresh.addAll(ids.where(_known.add));
    if (_fresh.isNotEmpty) {
      WidgetsBinding.instance.addPostFrameCallback((_) => _fresh.clear());
    }
  }

  @override
  Widget build(BuildContext context) => ListBar(
    controller: _controller,
    child: PickableText(
      onPicked: _app.pick,
      child: ListenableBuilder(
        listenable: Listenable.merge([
          _app.core.conversation,
          _app.core.catalog,
        ]),
        builder: (context, _) {
          final records = _app.core.conversation;
          _meet(records.ids);
          return AnchoredList(
            controller: _controller,
            ids: records.ids,
            gap: 14,
            padding: const EdgeInsets.symmetric(horizontal: ListBar.width),
            onReached: _reached,
            builder: (context, id) => Rise(
              animate: _fresh.contains(id),
              child: _Record(records.find(id)!),
            ),
          );
        },
      ),
    ),
  );
}

class _Record extends StatelessWidget {
  const _Record(this.entry);

  final ConversationEntry entry;

  static ConversationText? _joined(List<ConversationText> parts) {
    if (parts.length < 2) {
      return parts.firstOrNull;
    }
    return ConversationText(
      text: parts.map((part) => part.text).join(' '),
      language: parts.first.language,
      readings: parts.every((part) => part.readings == null)
          ? null
          : [
              for (final (index, part) in parts.indexed) ...[
                if (index > 0) _plain(' '),
                ...part.readings ?? [_plain(part.text)],
              ],
            ],
      readingsPending: parts.any((part) => part.readingsPending),
    );
  }

  static ReadingSpan _plain(String text) =>
      ReadingSpan(text: text, reading: null, language: null);

  @override
  Widget build(BuildContext context) {
    final tones = Tones.of(context);
    final mine = entry.channel == ConversationEntryChannel.self;
    final base = DefaultTextStyle.of(context).style;
    TextStyle style(ConversationText text, double size, Color color) =>
        languageStyle(
          base.copyWith(color: color),
          text.language,
        ).copyWith(fontSize: size, height: 1.3);
    final ink = mine ? tones.onContainer : tones.on;
    return Column(
      crossAxisAlignment: mine
          ? CrossAxisAlignment.end
          : CrossAxisAlignment.start,
      children: [
        Container(
          constraints: const BoxConstraints(maxWidth: 480),
          padding: const EdgeInsets.fromLTRB(20, 13, 20, 12),
          decoration: BoxDecoration(
            color: mine ? tones.container : tones.bg,
            borderRadius: BorderRadius.only(
              topLeft: const Radius.circular(22),
              topRight: const Radius.circular(22),
              bottomRight: Radius.circular(mine ? 8 : 22),
              bottomLeft: Radius.circular(mine ? 22 : 8),
            ),
          ),
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            mainAxisSize: MainAxisSize.min,
            children: [
              if (_joined(entry.source) case final source?)
                AnnotatedText(
                  source,
                  style: style(source, 19, tones.label),
                  readingSize: 13,
                ),
              for (final translation in entry.translations)
                AnnotatedText(
                  translation,
                  style: style(translation, 24, ink),
                  readingSize: 14,
                ),
              if (entry.failed)
                Text(
                  context.app.text('agent.history.translation_failed'),
                  style: base.copyWith(
                    fontSize: 19,
                    height: 1.3,
                    color: tones.primary,
                  ),
                ),
            ],
          ),
        ),
        Padding(
          padding: const EdgeInsets.fromLTRB(8, 4, 8, 0),
          child: Text(
            entry.time,
            style: base.copyWith(fontSize: 16, color: tones.label),
          ),
        ),
      ],
    );
  }
}
