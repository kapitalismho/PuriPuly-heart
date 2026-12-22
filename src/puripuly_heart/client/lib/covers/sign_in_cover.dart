import 'dart:async';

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
  SignInCover(this.provider, {this.then, this.translate = false, this.select});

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
  final bool? select;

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
  Provider? _running;
  Message? _problem;
  Provider? _failed;

  @override
  void initState() {
    super.initState();
    final sign = _app.core.accounts.value?.signIn;
    if (sign != null) {
      unawaited(_start(Provider.fromJson(sign.provider)));
    } else if (widget.page.provider == Provider.openrouter) {
      unawaited(_start(Provider.openrouter));
    }
  }

  @override
  void dispose() {
    if (_running != null) {
      unawaited(_app.core.run(const AccountsCancelSignInCommand()));
    }
    _identity.dispose();
    _credential.dispose();
    super.dispose();
  }

  Future<void> _start(Provider provider) async {
    if (_running != null) {
      return;
    }
    final identity = _identity.text.trim();
    if (provider == Provider.qq &&
        (identity.isEmpty ||
            identity.length > 128 ||
            identity.contains(RegExp(r'\s')) ||
            !_certificate.hasMatch(_credential.text.trim()))) {
      setState(() {
        _failed = provider;
        _problem = const Message(id: 'qq_auth.error.invalid_input', values: {});
      });
      return;
    }
    setState(() {
      _running = provider;
      _problem = null;
    });
    final page = widget.page;
    final chatgpt = provider == Provider.chatgpt;
    final other = chatgpt && page.provider != Provider.chatgpt;
    final reply = await _app.core.run(
      AccountsSignInCommand(
        provider: provider,
        qqIdentity: provider == Provider.qq ? identity : null,
        credential: provider == Provider.qq ? _credential.text.trim() : null,
        enableTranslation: page.translate ? true : null,
        selectTranslation: chatgpt && (other || (page.select ?? false))
            ? true
            : null,
      ),
    );
    if (!mounted) {
      return;
    }
    _running = null;
    final operation = reply.operation;
    if (operation?.code == 'in_progress') {
      return;
    }
    if (operation?.status == OperationStatus.applied ||
        operation?.status == OperationStatus.degraded) {
      final message = operation?.message;
      if (message != null) {
        _app.tell(
          message,
          tone: operation!.status == OperationStatus.applied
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
      return;
    }
    if (operation?.status == OperationStatus.cancelled) {
      if (CoverScope.isOpen(context)) {
        _app.nav.close(page: page);
      }
      return;
    }
    setState(() {
      _failed = provider;
      _problem =
          operation?.message ??
          const Message(id: 'operation.failed', values: {});
    });
  }

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: _app.core.accounts,
    builder: (context, _) => switch (_running) {
      final running? => _Waiting(
        key: const ValueKey('waiting'),
        provider: running,
        sign: _app.core.accounts.value?.signIn,
        onReopen: () => _app.core.run(AccountsSignInCommand(provider: running)),
        onCancel: () => _app.nav.close(page: widget.page),
      ),
      null when widget.page.provider == Provider.chatgpt => _chatGpt(),
      null when widget.page.provider == Provider.qq => _qq(),
      null when widget.page.provider == Provider.openrouter => _openRouter(),
      null => _discord(),
    },
  );

  String get _again =>
      (_problem?.id.contains('pending') ?? false)
      ? 'discord_auth.resume'
      : 'discord_auth.retry';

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
                        ? text(_again)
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
              alignment: Alignment.centerLeft,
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
              child: Align(
                alignment: Alignment.centerLeft,
                child: FitText(steps, size: 25, lines: null, height: 1.5),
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
                ),
              ),
              const SizedBox(width: 20),
              Expanded(
                child: LabelField(
                  label: text('qq_auth.credential.label'),
                  controller: _credential,
                  obscure: true,
                  onSubmitted: (_) => _start(Provider.qq),
                ),
              ),
            ],
          ),
          SizedBox(
            height: 90,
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
                        ? text(
                            _again == 'discord_auth.resume'
                                ? 'qq_auth.resume'
                                : 'qq_auth.retry',
                          )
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
    final parts = text('chatgpt_auth.body').split('\n\n');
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
              child: FitText(parts.first, size: 34, lines: 3, height: 1.4),
            ),
          ),
          const SizedBox(height: 28),
          Enter(
            kind: EnterKind.item,
            child: FitText(
              parts.skip(1).join('\n'),
              size: 26,
              lines: 3,
              height: 1.45,
              color: Tones.of(context).label,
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
    required this.sign,
    required this.onReopen,
    required this.onCancel,
  });

  final Provider provider;
  final SignIn? sign;
  final VoidCallback onReopen;
  final VoidCallback onCancel;

  @override
  Widget build(BuildContext context) {
    final text = context.app.text;
    final body = text(switch ((provider, sign?.phase)) {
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
              if (sign?.authorizationUrl != null) ...[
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
