import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/covers.dart';
import '../app/links.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../core/protocol.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/kit.dart';
import '../ui/slab.dart';
import '../ui/tokens.dart';
import 'sign_in_cover.dart';

String accountState(AppModel app, ChatGptAccount? account) =>
    switch (account) {
      ChatGptAccount(signedIn: true, :final email?) => email,
      ChatGptAccount(signedIn: true) => app.text(
        'settings.chatgpt_account.connected',
      ),
      _ => app.text('settings.chatgpt_account.connect'),
    };

class AccountKeys extends StatelessWidget {
  const AccountKeys({super.key});

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: context.app.core.accounts,
    builder: (context, _) => _keys(context),
  );

  Widget _keys(BuildContext context) {
    final app = context.app;
    final tones = Tones.of(context);
    final accounts = app.core.accounts.value;
    final chatgpt = accounts?.chatgpt;
    final managed = accounts?.managed;
    final signedIn = chatgpt?.signedIn ?? false;
    final warn = chatgpt?.signInRequired ?? false;
    final left = managed?.remainingPercent;
    return Row(
      children: [
        Expanded(
          child: Enter(
            kind: EnterKind.key,
            child: Slab(
              kind: keyKind(
                context,
                depth: 12,
                strong: true,
                tone: warn ? KeyTone.warn : KeyTone.normal,
              ),
              height: 84,
              on: signedIn && !warn,
              label: 'ChatGPT',
              onTap: () => app.nav.open(
                signedIn && !warn
                    ? AccountCover()
                    : SignInCover(Provider.chatgpt),
              ),
              child: Padding(
                padding: const EdgeInsets.symmetric(horizontal: 22),
                child: Row(
                  spacing: 20,
                  children: [
                    const FitText('ChatGPT', size: 28, height: 1.16),
                    Expanded(
                      child: FitText(
                        accountState(app, chatgpt),
                        size: 22,
                        opacity: .72,
                        align: TextAlign.right,
                      ),
                    ),
                  ],
                ),
              ),
            ),
          ),
        ),
        if (managed?.remainingVisible ?? false) ...[
          const SizedBox(width: 32),
          Expanded(
            child: Enter(
              kind: EnterKind.key,
              child: SizedBox(
                height: 84,
                child: Row(
                  spacing: 20,
                  children: [
                    FitText(
                      app.text('settings.managed_key.title'),
                      size: 28,
                      height: 1.16,
                      color: tones.label,
                    ),
                    Expanded(
                      child: Align(
                        alignment: Alignment.centerRight,
                        child: Mark(
                          share: (left ?? 0) / 100,
                          child: FitText(
                            left == null
                                ? app.text(
                                    'settings.managed_trial_usage'
                                    '.remaining_placeholder',
                                  )
                                : app.text(
                                    'settings.managed_trial_usage.remaining',
                                    {'percent': left},
                                  ),
                            size: 34,
                            height: 1.16,
                          ),
                        ),
                      ),
                    ),
                    const SizedBox(width: 12),
                  ],
                ),
              ),
            ),
          ),
        ],
      ],
    );
  }
}

final class AccountCover extends CoverPage {
  @override
  String get name => 'account:chatgpt';

  @override
  bool get once => true;

  @override
  Widget build(BuildContext context) {
    final app = context.app;
    final text = app.text;
    return ListenableBuilder(
      listenable: app.core.accounts,
      builder: (context, _) => SheetBody(
        child: Stack(
          children: [
            Positioned(
              left: 12,
              top: 10,
              right: 0,
              child: Align(
                alignment: Alignment.centerLeft,
                child: Enter(
                  kind: EnterKind.item,
                  child: const Mark(
                    child: FitText('ChatGPT', size: 150, height: 1.15),
                  ),
                ),
              ),
            ),
            Positioned(
              left: 12,
              right: 12,
              top: 197,
              child: Enter(
                kind: EnterKind.item,
                child: FitText(
                  accountState(app, app.core.accounts.value?.chatgpt),
                  size: 44,
                  height: 1.35,
                ),
              ),
            ),
            Positioned(
              left: 12,
              bottom: 32,
              width: 480,
              child: Column(
                spacing: 38,
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  KeyCap(
                    text('settings.chatgpt_account.manage_usage'),
                    size: KeySize.value,
                    tone: KeyTone.go,
                    onTap: () => app.open(chatGptUsageUrl),
                  ),
                  FlatWord(
                    text('settings.chatgpt_account.sign_out'),
                    onTap: () {
                      app.nav.close(page: this);
                      unawaited(
                        app.run(
                          const AccountsSignOutCommand(
                            provider: AccountsSignOutCommandProvider.chatgpt,
                          ),
                        ),
                      );
                    },
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
    );
  }
}
