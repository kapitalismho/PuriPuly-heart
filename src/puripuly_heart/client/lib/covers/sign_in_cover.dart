import 'dart:async';

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../app/toasts.dart';
import '../core/protocol.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/kit.dart';
import '../ui/tokens.dart';
import 'slab_card.dart';

typedef Provider = AccountsSignInCommandProvider;

final class SignInCover extends CoverPage {
  SignInCover(
    this.provider, {
    this.then,
    this.translate = false,
    this.select = false,
    this.start = false,
  });

  factory SignInCover.managed(
    AppModel app, {
    VoidCallback? then,
    bool translate = false,
  }) => SignInCover(
    switch (app.core.accounts.value?.managed.signInWith) {
      ManagedAccountSignInWith.qq => Provider.qq,
      _ => Provider.discord,
    },
    then: then,
    translate: translate,
  );

  final Provider provider;
  final VoidCallback? then;
  final bool translate;
  final bool select;
  final bool start;

  @override
  String get name => 'sign-in:${provider.name}';

  @override
  bool get once => true;

  @override
  Widget build(BuildContext context) => _SignInSheet(page: this);
}

class _SignInSheet extends StatefulWidget {
  const _SignInSheet({required this.page});

  final SignInCover page;

  @override
  State<_SignInSheet> createState() => _SignInSheetState();
}

class _SignInSheetState extends State<_SignInSheet> {
  static final _certificate = RegExp(r'^[0-9a-f]{64}$');

  late final AppModel _app = context.app;
  final _identity = TextEditingController();
  final _credential = TextEditingController();
  final _secret = FocusNode();
  Provider? _running;
  bool _startedHere = false;
  bool _quiet = false;
  SignIn? _sign;
  Message? _problem;
  Provider? _failed;

  AccountsState? get _accounts => _app.core.accounts.value;

  @override
  void initState() {
    super.initState();
    _sign = _accounts?.signIn;
    _app.core.accounts.addListener(_followed);
    final page = widget.page;
    if (_sign == null && (page.start || page.provider == Provider.openrouter)) {
      unawaited(_start(page.provider));
    }
  }

  @override
  void dispose() {
    if (_startedHere && (_running != null || _sign != null)) {
      unawaited(_app.core.run(const AccountsCancelSignInCommand()));
    }
    _app.core.accounts.removeListener(_followed);
    _identity.dispose();
    _credential.dispose();
    _secret.dispose();
    super.dispose();
  }

  void _followed() {
    final before = _sign;
    final now = _accounts?.signIn;
    if (now == null && _running != null) {
      setState(() {});
      return;
    }
    setState(() => _sign = now);
    if (before != null &&
        now == null &&
        _connected(Provider.fromJson(before.provider)) &&
        CoverScope.isOpen(context)) {
      _app.nav.close(page: widget.page, wash: true);
      widget.page.then?.call();
    }
  }

  bool _connected(Provider provider) => switch (provider) {
    Provider.chatgpt => _accounts?.chatgpt.signedIn ?? false,
    Provider.openrouter =>
      _app.core.credential('openrouter_api_key')?.present ?? false,
    Provider.discord ||
    Provider.qq => _accounts?.managed.credentialPresent ?? false,
  };

  bool _acceptable(String identity, String credential) =>
      identity.isNotEmpty &&
      identity.length <= 128 &&
      !identity.contains(RegExp(r'\s')) &&
      _certificate.hasMatch(credential);

  Future<void> _start(Provider provider) async {
    if (_running != null || _sign != null) {
      return;
    }
    final qq = provider == Provider.qq;
    if (_app.panel) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (mounted) _app.say(qq ? 'steamvr.typing' : 'steamvr.browser');
      });
      if (qq) return;
    }
    final identity = _identity.text.trim();
    final credential = _credential.text.trim();
    if (qq && !_acceptable(identity, credential)) {
      setState(() {
        _failed = provider;
        _problem = const Message(id: 'qq_auth.error.invalid_input', values: {});
      });
      return;
    }
    final page = widget.page;
    final chatgpt = provider == Provider.chatgpt;
    final other = chatgpt && page.provider != Provider.chatgpt;
    final managed = qq || provider == Provider.discord;
    setState(() {
      _running = provider;
      _quiet = chatgpt && _connected(provider);
      _problem = null;
    });
    _startedHere = true;
    final reply = await _app.core.run(
      AccountsSignInCommand(
        provider: provider,
        qqIdentity: qq ? identity : null,
        credential: qq ? credential : null,
        enableTranslation:
            page.translate || other || (managed && page.then == null)
            ? true
            : null,
        selectTranslation: other || (chatgpt && page.select) ? true : null,
      ),
    );
    if (!mounted) {
      return;
    }
    _running = null;
    _sign = _accounts?.signIn;
    final operation = reply.operation;
    switch (operation?.status) {
      case OperationStatus.applied || OperationStatus.degraded:
        if (operation!.message case final message?) {
          _app.tell(
            message,
            tone: operation.status == OperationStatus.applied
                ? ToastTone.plain
                : ToastTone.warn,
          );
        }
        if (CoverScope.isOpen(context)) {
          _app.nav.close(page: page, wash: true);
          if (!other) {
            page.then?.call();
          }
        }
      case OperationStatus.cancelled:
        if (CoverScope.isOpen(context)) {
          _app.nav.close(page: page);
        }
      case OperationStatus.noop:
        setState(() {});
      default:
        setState(() {
          _failed = provider;
          _problem =
              operation?.message ??
              const Message(id: 'operation.failed', values: {});
        });
    }
  }

  void _reopen(Provider provider) {
    if (_app.panel) _app.say('steamvr.browser');
    unawaited(_app.core.run(AccountsSignInCommand(provider: provider)));
  }

  Widget? _waiting() {
    final running =
        _running ??
        switch (_sign) {
          final sign? => Provider.fromJson(sign.provider),
          null => null,
        };
    final live = _accounts?.signIn;
    if (running == null || (live == null && _quiet)) {
      return null;
    }
    final sign = live ?? _sign;
    final opens =
        live?.authorizationUrl != null &&
        (live!.phase == SignInPhase.authorizationRequired ||
            (running == Provider.chatgpt &&
                live.phase == SignInPhase.recoveryStarted));
    return _Waiting(
      key: const ValueKey('waiting'),
      provider: running,
      phase: sign?.phase,
      onReopen: opens ? () => _reopen(running) : null,
      onCancel: () => _app.nav.close(page: widget.page),
    );
  }

  @override
  Widget build(BuildContext context) =>
      _waiting() ??
      switch (widget.page.provider) {
        Provider.chatgpt => _chatGpt(),
        Provider.qq => _qq(),
        Provider.openrouter => _openRouter(),
        Provider.discord => _discord(),
      };

  bool get _paused =>
      _problem != null &&
      (_problem!.id.endsWith('.recovery_pending') ||
          _problem!.id.endsWith('.delivery_ack_pending'));

  Widget _trouble() => FitText(
    _problem == null ? '' : _app.text.message(_problem!),
    size: 26,
    lines: 3,
    height: 1.35,
    color: Tones.of(context).primary,
  );

  Widget _discord() {
    final text = _app.text;
    final [first, ways, last] = text('discord_auth.body').split('\n\n');
    final [_, discord, chatgpt] = ways.split('\n');
    String about(String way) => way.split(RegExp(r'[:：]\s*')).skip(1).join(' ');
    return SheetBody(
      top: 44,
      bottom: 40,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Enter(
            kind: EnterKind.item,
            child: Padding(
              padding: const EdgeInsets.only(right: 90),
              child: FitText(first, size: 34, lines: 2, height: 1.4),
            ),
          ),
          const Spacer(),
          SizedBox(
            height: 400,
            child: Row(
              children: [
                Expanded(
                  child: SlabCard(
                    word: '800',
                    label: _failed == Provider.discord
                        ? text(
                            _paused
                                ? 'discord_auth.resume'
                                : 'discord_auth.retry',
                          )
                        : text('discord_auth.continue'),
                    about: about(discord),
                    hot: true,
                    onTap: () => _start(Provider.discord),
                  ),
                ),
                const SizedBox(width: 20),
                Expanded(
                  child: SlabCard(
                    word: 'Plus',
                    label: text('openrouter.handoff.chatgpt'),
                    about: about(chatgpt),
                    onTap: () => _start(Provider.chatgpt),
                  ),
                ),
              ],
            ),
          ),
          const Spacer(),
          SizedBox(
            height: 118,
            child: Align(
              alignment: Alignment.bottomLeft,
              child: _problem != null
                  ? _trouble()
                  : Enter(
                      kind: EnterKind.item,
                      child: FitText(
                        last,
                        size: 23,
                        lines: 4,
                        height: 1.5,
                        color: Tones.of(context).label,
                      ),
                    ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _qq() {
    final text = _app.text;
    final [first, steps, last] = text('qq_auth.body').split('\n\n');
    final group = RegExp(r'\d{9}').stringMatch(steps)!;
    final tones = Tones.of(context);
    return SheetBody(
      top: 44,
      bottom: 40,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Enter(
            kind: EnterKind.item,
            child: Padding(
              padding: const EdgeInsets.only(right: 90),
              child: FitText(first, size: 32, lines: 2, height: 1.4),
            ),
          ),
          const SizedBox(height: 20),
          Expanded(
            child: Enter(
              kind: EnterKind.item,
              child: Row(
                children: [
                  Expanded(
                    child: FitText(steps, size: 25, lines: null, height: 1.5),
                  ),
                  const SizedBox(width: 24),
                  KeyCap(
                    group,
                    note: text('menu.copy'),
                    width: 240,
                    height: 92,
                    textSize: 32,
                    onTap: () => _copy(group),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 20),
          Row(
            children: [
              Expanded(
                child: LabelField(
                  label: text('qq_auth.qq_identity.label'),
                  controller: _identity,
                  maxLength: 128,
                  onSubmitted: (_) => _secret.requestFocus(),
                ),
              ),
              const SizedBox(width: 20),
              Expanded(
                child: LabelField(
                  label: text('qq_auth.credential.label'),
                  controller: _credential,
                  focusNode: _secret,
                  obscure: true,
                  onSubmitted: (_) => _start(Provider.qq),
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          Row(
            children: [
              for (final (index, field) in const [
                'qq_identity',
                'credential',
              ].indexed) ...[
                if (index > 0) const SizedBox(width: 20),
                Expanded(
                  child: Padding(
                    padding: const EdgeInsets.symmetric(horizontal: 6),
                    child: FitText(
                      text('qq_auth.$field.helper'),
                      size: 18,
                      color: tones.label,
                    ),
                  ),
                ),
              ],
            ],
          ),
          SizedBox(
            height: 96,
            child: Align(
              alignment: Alignment.centerLeft,
              child: _problem != null
                  ? _trouble()
                  : FitText(
                      last,
                      size: 23,
                      lines: 2,
                      height: 1.45,
                      color: tones.label,
                    ),
            ),
          ),
          SizedBox(
            height: 220,
            child: Row(
              children: [
                Expanded(
                  child: SlabCard(
                    label: _failed == Provider.qq
                        ? text(_paused ? 'qq_auth.resume' : 'qq_auth.retry')
                        : text('qq_auth.submit'),
                    word: '800',
                    hot: true,
                    lines: 1,
                    onTap: () => _start(Provider.qq),
                  ),
                ),
                const SizedBox(width: 20),
                Expanded(
                  child: SlabCard(
                    label: text('openrouter.handoff.chatgpt'),
                    word: 'Plus',
                    lines: 1,
                    onTap: () => _start(Provider.chatgpt),
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(height: 18),
        ],
      ),
    );
  }

  void _copy(String words) {
    unawaited(Clipboard.setData(ClipboardData(text: words)));
    _app.say('menu.copied');
  }

  Widget _openRouter() => SheetBody(
    top: 118,
    bottom: 58,
    child: Column(
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Expanded(
          child: Align(alignment: Alignment.topLeft, child: _trouble()),
        ),
        KeyCap(
          _app.text('discord_auth.retry'),
          size: KeySize.value,
          tone: KeyTone.go,
          onTap: () => _start(Provider.openrouter),
        ),
      ],
    ),
  );

  Widget _chatGpt() {
    final text = _app.text;
    return SheetBody(
      top: 44,
      bottom: 58,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Enter(
            kind: EnterKind.item,
            child: Padding(
              padding: const EdgeInsets.only(right: 90),
              child: FitText(
                text('chatgpt_auth.body'),
                size: 34,
                lines: 3,
                height: 1.4,
              ),
            ),
          ),
          const SizedBox(height: 28),
          Expanded(
            child: Align(alignment: Alignment.bottomLeft, child: _trouble()),
          ),
          const SizedBox(height: 28),
          SizedBox(
            height: 340,
            child: SlabCard(
              word: 'Plus',
              label: _failed == null
                  ? text('chatgpt_auth.continue')
                  : text('discord_auth.retry'),
              hot: true,
              onTap: () => _start(Provider.chatgpt),
            ),
          ),
        ],
      ),
    );
  }
}

class _Waiting extends StatelessWidget {
  const _Waiting({
    super.key,
    required this.provider,
    required this.phase,
    required this.onReopen,
    required this.onCancel,
  });

  final Provider provider;
  final SignInPhase? phase;
  final VoidCallback? onReopen;
  final VoidCallback onCancel;

  @override
  Widget build(BuildContext context) {
    final text = context.app.text;
    final body = text(switch ((provider, phase)) {
      (Provider.qq, _) => 'qq_auth.waiting_body',
      (Provider.discord, SignInPhase.callbackReceived) =>
        'discord_auth.callback_received_body',
      (Provider.discord, SignInPhase.recoveryStarted) =>
        'discord_auth.recovering_body',
      (Provider.discord, _) => 'discord_auth.waiting_body',
      (Provider.openrouter, _) => 'settings.chatgpt_account.in_progress',
      (_, SignInPhase.recoveryStarted) => 'chatgpt_auth.retrying',
      _ => 'chatgpt_auth.waiting_body',
    });
    return SheetBody(
      top: 118,
      bottom: 58,
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Expanded(
            child: Enter(
              kind: EnterKind.item,
              child: FitText(body, size: 44, lines: null, height: 1.4),
            ),
          ),
          const SizedBox(height: 30),
          Row(
            children: [
              Ring(size: 72, color: Tones.of(context).primary),
              const Spacer(),
              if (onReopen != null) ...[
                SizedBox(
                  width: 420,
                  child: KeyCap(
                    text('settings.chatgpt_account.reopen'),
                    size: KeySize.value,
                    textSize: 34,
                    onTap: onReopen,
                  ),
                ),
                const SizedBox(width: 20),
              ],
              SizedBox(
                width: 280,
                child: KeyCap(
                  text('discord_auth.cancel'),
                  size: KeySize.value,
                  textSize: 34,
                  onTap: onCancel,
                ),
              ),
            ],
          ),
        ],
      ),
    );
  }
}
