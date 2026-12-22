import 'dart:async';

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
import '../ui/marked_text.dart';
import '../ui/rise.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'dashboard.dart';

const _left = Rect.fromLTWH(0, 0, 492, 689);

class ChatScreen extends StatefulWidget {
  const ChatScreen({super.key});

  @override
  State<ChatScreen> createState() => _ChatScreenState();
}

class _ChatScreenState extends State<ChatScreen> {
  late final AppModel _app = context.app;
  bool _dictating = false;

  @override
  void initState() {
    super.initState();
    _app.core.chat.addListener(_heard);
    _heard();
  }

  @override
  void dispose() {
    _app.core.chat.removeListener(_heard);
    super.dispose();
  }

  void _heard() {
    final dictation = _app.core.chat.value?.dictation;
    final active = dictation?.active ?? false;
    if (active && dictation!.text != _app.chatText.text) {
      _app.chatText.value = TextEditingValue(
        text: dictation.text,
        selection: TextSelection.collapsed(offset: dictation.text.length),
      );
    }
    if (active != _dictating) {
      setState(() => _dictating = active);
    }
  }

  Future<void> _voice() async {
    if (_dictating) {
      _app.chatText.clear();
      await _app.core.run(const ChatDictationStopCommand(send: true));
      return;
    }
    await _app.run(ChatDictationStartCommand(base: _app.chatText.text));
  }

  Future<void> _send(String typed) async {
    if (_dictating) {
      unawaited(_app.core.run(const ChatDictationStopCommand(send: false)));
    }
    await _app.ask(typed);
  }

  @override
  Widget build(BuildContext context) {
    final app = _app;
    final tones = Tones.of(context);
    return ListenableBuilder(
      listenable: Listenable.merge([app.core.chat, app.nav]),
      builder: (context, _) {
        final chat = app.core.chat.value;
        final ready = chat?.enabled ?? false;
        final card = chat?.cards.firstOrNull;
        final history = card == null && app.nav.aside == Aside.history;
        final covered = card != null || history;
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
              'HISTORY',
              const DrawnIcon(Drawn.history, size: 80),
              () => app.nav.setAside(Aside.history),
            ),
            tile(
              1,
              'FOLDER',
              const DrawnIcon(Drawn.folder, size: 80),
              () {
                final folder = app.core.app.value?.logDirectory;
                if (folder != null) {
                  app.open(folder);
                }
              },
            ),
            tile(
              2,
              'NEW',
              const DrawnIcon(Drawn.fresh, size: 80),
              ready ? () => app.run(const ChatResetCommand()) : null,
            ),
            tile(
              3,
              _dictating ? 'STOP' : 'VOICE',
              _dictating
                  ? const Glyph(Icons$.stop, size: 80)
                  : const Glyph(Icons$.mic, size: 80),
              ready ? _voice : null,
              on: _dictating,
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
                      key: ValueKey('${card.runtimeType}:${_id(card)}'),
                      card,
                    ),
                    null when history => const HistoryCard(
                      key: ValueKey('history'),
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
              child: Stack(
                children: [
                  const Positioned(
                    left: 24,
                    right: 24,
                    top: 24,
                    bottom: 108,
                    child: _Talk(),
                  ),
                  Positioned(
                    left: 24,
                    right: 24,
                    bottom: 24,
                    child: AnimatedOpacity(
                      duration: Time.hover,
                      opacity: ready ? 1 : .45,
                      child: IgnorePointer(
                        ignoring: !ready,
                        child: Well(
                          height: 66,
                          child: Entry(
                            controller: app.chatText,
                            focusNode: ready ? app.entryFocus : null,
                            onSubmitted: _send,
                          ),
                        ),
                      ),
                    ),
                  ),
                ],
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
  ChatReportCard(:final id, :final status) => '$id:${status.value}',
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

class _Talk extends StatefulWidget {
  const _Talk();

  @override
  State<_Talk> createState() => _TalkState();
}

class _TalkState extends State<_Talk> {
  static const _cadence = Duration(milliseconds: 150);

  late final AppModel _app = context.app;
  final _controller = GlideController();
  final _shown = <String, int>{};
  final _spokenAs = <String, String>{};
  final _old = <String>{};
  Timer? _reveal;
  String? _reply;
  bool _first = true;

  @override
  void initState() {
    super.initState();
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
    return Align(
      alignment: Alignment.topLeft,
      child: PickableText(
        onPicked: _app.pick,
        child: ScrollConfiguration(
          behavior: const PlainScroll(),
          child: SingleChildScrollView(
            controller: _controller,
            reverse: true,
            physics: const _KeepsPlace(),
            child: RepaintBoundary(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  for (final (index, line) in lines.indexed)
                    Rise(
                      key: ValueKey(line.id),
                      animate: !first && fresh.contains(line.id),
                      grow: true,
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
    );
  }
}

class _KeepsPlace extends ClampingScrollPhysics {
  const _KeepsPlace({super.parent});

  @override
  _KeepsPlace applyTo(ScrollPhysics? ancestor) =>
      _KeepsPlace(parent: buildParent(ancestor));

  @override
  double adjustPositionForNewDimensions({
    required ScrollMetrics oldPosition,
    required ScrollMetrics newPosition,
    required bool isScrolling,
    required double velocity,
  }) {
    final grown = newPosition.maxScrollExtent - oldPosition.maxScrollExtent;
    if (oldPosition.pixels > 4 && grown > 0) {
      return newPosition.pixels + grown;
    }
    return super.adjustPositionForNewDimensions(
      oldPosition: oldPosition,
      newPosition: newPosition,
      isScrolling: isScrolling,
      velocity: velocity,
    );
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
              Ring(
                size: 20,
                stroke: 4,
                margin: 0,
                color: tones.primary,
              ),
              const SizedBox(width: 10),
            ],
            Expanded(
              child: Text(
                keepWords(line.text),
                textAlign: line.kind == _LineKind.system
                    ? TextAlign.center
                    : TextAlign.start,
                style: base.copyWith(
                  fontSize: 21,
                  height: 1.3,
                  color: tones.label,
                ),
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
  const _BackWord({required this.onTap});

  final VoidCallback onTap;

  @override
  Widget build(BuildContext context) => Positioned(
    left: 24,
    top: 24,
    height: 52,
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
  bool _entering = false;
  bool _busy = false;

  @override
  void initState() {
    super.initState();
    final card = widget.card;
    _entering = card is ChatKeyEntryCard && card.consoleAction == null;
    _focus.addListener(() {
      if (!_focus.hasFocus && !_busy) {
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
    if (_busy) {
      return;
    }
    setState(() => _busy = true);
    await _app.run(command);
    if (mounted) {
      setState(() => _busy = false);
    }
  }

  void _dismiss() => unawaited(
    _app.core.run(ChatDismissCommand(card: _id(widget.card).split(':').first)),
  );

  Future<void> _openSetup(String action) async {
    final reply = await _app.core.run(ChatOpenSetupCommand(action: action));
    if (!_app.report(reply) || reply.result == null) {
      return;
    }
    final setup = SetupResult.fromJson(reply.result!);
    if (setup.url case final url?) {
      _app.open(url);
    } else if (setup.signIn case final provider?) {
      _app.nav.open(SignInCover(Provider.fromJson(provider)));
    }
  }

  Future<void> _enter() async {
    final value = _key.text.trim();
    final card = widget.card;
    if (value.isEmpty || _busy || card is! ChatKeyEntryCard) {
      return;
    }
    setState(() => _busy = true);
    final reply = await _app.core.run(
      ChatEnterKeyCommand(card: card.id, value: value),
    );
    if (_app.report(reply)) {
      _app.say(
        'snackbar.verification_ok',
        values: {'provider': _provider(card.provider)},
      );
    } else {
      _shake.value++;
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
      ChatKeyEntryCard(:final provider, :final consoleAction?)
          when !_entering =>
        _tap(
          onTap: () {
            unawaited(_openSetup(consoleAction));
            setState(() => _entering = true);
            WidgetsBinding.instance.addPostFrameCallback(
              (_) => _focus.requestFocus(),
            );
          },
          child: _Pair(
            label: _provider(provider),
            value: text('agent_chat.key.create'),
          ),
        ),
      ChatKeyEntryCard(:final consoleAction) => _panel(
        onBack: () {
          _key.clear();
          consoleAction == null
              ? _dismiss()
              : setState(() => _entering = false);
        },
        child: Column(
          mainAxisAlignment: MainAxisAlignment.center,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            _Small(text('agent_chat.key.label')),
            const SizedBox(height: 22),
            ShakeOn(
              signal: _shake,
              child: Well(
                height: 92,
                child: Entry(
                  controller: _key,
                  focusNode: _focus,
                  obscure: true,
                  onSubmitted: (_) => _enter(),
                ),
              ),
            ),
          ],
        ),
      ),
      ChatChangeCard(:final id, :final changes) => _tap(
        onTap: _busy ? null : () => _run(ChatConfirmCommand(card: id)),
        child: _changes(changes),
      ),
      ChatReportCard(:final id, :final status, :final ticket) => switch (status) {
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

  Widget _changes(List<ChatChange> changes) {
    final text = _app.text;
    String join(List<Object> values) => values.map(text.any).join(' · ');
    final alone = changes.length < 2;
    Widget block(ChatChange change) => Column(
      mainAxisSize: MainAxisSize.min,
      children: [
        _Small(text.any(change.label), size: alone ? 30 : 26),
        SizedBox(height: alone ? 18 : 8),
        _Big(
          change.before.isEmpty ? '—' : join(change.before),
          size: alone ? 48 : 38,
        ),
        SizedBox(height: alone ? 32 : 10),
        DrawnIcon(
          Drawn.down,
          size: alone ? 48 : 36,
          color: Tones.of(context).label,
        ),
        SizedBox(height: alone ? 32 : 10),
        _Big(
          join(change.after),
          size: change.long
              ? 24
              : alone
              ? 48
              : 38,
          lines: 2,
        ),
      ],
    );
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        for (final (index, change) in changes.indexed) ...[
          if (index > 0) ...[
            const SizedBox(height: 34),
            ColoredBox(
              color: Tones.of(context).edge,
              child: const SizedBox(height: 2),
            ),
            const SizedBox(height: 34),
          ],
          block(change),
        ],
      ],
    );
  }

  Widget _tap({required VoidCallback? onTap, required Widget child}) =>
      onTap == null
      ? _panel(child: child)
      : Padding(
          padding: const EdgeInsets.only(bottom: 16),
          child: Slab(
            kind: tileKind(context, ink: Tones.of(context).on),
            onTap: onTap,
            child: _body(_dismiss, child, quiet: false),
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
                      child: SizedBox(width: 444, child: child),
                    ),
            ),
          ),
          _BackWord(onTap: onBack),
        ],
      );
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
  const _Big(this.text, {this.size = 48, this.lines = 2});

  final String text;
  final double size;
  final int lines;

  @override
  Widget build(BuildContext context) => FitText(
    text,
    size: size,
    lines: lines,
    height: 1.2,
    align: TextAlign.center,
  );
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

class HistoryCard extends StatefulWidget {
  const HistoryCard({super.key});

  @override
  State<HistoryCard> createState() => _HistoryCardState();
}

class _HistoryCardState extends State<HistoryCard> {
  final _known = <String>{};
  bool _opened = false;

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    return DecoratedBox(
      decoration: BoxDecoration(
        color: Tones.of(context).surface,
        borderRadius: BorderRadius.circular(panelRadius),
      ),
      child: Stack(
        children: [
          Positioned(
            left: 0,
            right: 0,
            top: 92,
            bottom: 0,
            child: PickableText(
              onPicked: app.pick,
              child: ListenableBuilder(
                listenable: Listenable.merge([
                  app.core.conversation,
                  app.core.catalog,
                ]),
                builder: (context, _) {
                  final records = app.core.conversation;
                  final fresh = _opened;
                  _opened = true;
                  return AnchoredList(
                    ids: records.ids,
                    gap: 14,
                    padding: const EdgeInsets.fromLTRB(24, 0, 24, 20),
                    builder: (context, id) {
                      final entry = records.find(id)!;
                      return Rise(
                        animate: _known.add(id) && fresh,
                        child: _Record(entry),
                      );
                    },
                  );
                },
              ),
            ),
          ),
          _BackWord(onTap: () => app.nav.setAside(null)),
        ],
      ),
    );
  }
}

class _Record extends StatelessWidget {
  const _Record(this.entry);

  final ConversationEntry entry;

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
          constraints: const BoxConstraints(maxWidth: 380),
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
              for (final source in entry.source)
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
            style: base.copyWith(
              fontSize: 16,
              height: 1.2,
              color: tones.label,
            ),
          ),
        ),
      ],
    );
  }
}
