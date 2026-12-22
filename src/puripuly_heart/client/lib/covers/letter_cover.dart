import 'dart:async';

import 'package:flutter/widgets.dart';

import '../app/links.dart';
import '../app/model.dart';
import '../app/nav.dart';
import '../core/protocol.dart';
import '../ui/enter.dart';
import '../ui/fit_text.dart';
import '../ui/icons.dart';
import 'sign_in_cover.dart';
import 'slab_card.dart';

final class LetterCover extends CoverPage {
  @override
  String get name => 'letter';

  @override
  bool get once => true;

  @override
  Widget build(BuildContext context) => _LetterSheet(page: this);
}

class _LetterSheet extends StatefulWidget {
  const _LetterSheet({required this.page});

  final LetterCover page;

  @override
  State<_LetterSheet> createState() => _LetterSheetState();
}

class _LetterSheetState extends State<_LetterSheet> {
  late final AppModel _app = context.app;

  @override
  void dispose() {
    _app.letterClosed();
    super.dispose();
  }

  void _chatGpt() {
    _app.nav.close(page: widget.page);
    if (_app.core.accounts.value?.chatgpt.signedIn ?? false) {
      unawaited(
        _app.run(
          const AccountsSignInCommand(
            provider: Provider.chatgpt,
            selectTranslation: true,
            enableTranslation: true,
          ),
        ),
      );
    } else {
      _app.nav.open(
        SignInCover(
          Provider.chatgpt,
          select: true,
          translate: true,
          start: true,
        ),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final text = _app.text;
    return Stack(
      fit: StackFit.expand,
      children: [
        Positioned(
          left: 136,
          top: 40,
          width: 560,
          bottom: 40,
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              for (var part = 1; part <= 6; part++) ...[
                if (part > 1) const SizedBox(height: 20),
                Enter(
                  kind: EnterKind.item,
                  child: FitText(
                    text('openrouter.handoff.letter.p$part'),
                    size: part == 1 ? 33 : 24,
                    lines: null,
                    height: part == 1 ? 1.4 : 1.55,
                  ),
                ),
              ],
            ],
          ),
        ),
        Positioned(
          right: 56,
          top: 64,
          width: 330,
          bottom: 52,
          child: Column(
            children: [
              Expanded(
                child: SlabCard(
                  word: 'Plus',
                  label: text('openrouter.handoff.chatgpt'),
                  hot: true,
                  onTap: _chatGpt,
                ),
              ),
              const SizedBox(height: 34),
              Expanded(
                child: SlabCard(
                  icon: Drawn.key,
                  label: text('openrouter.handoff.guide'),
                  onTap: () {
                    _app.nav.close(page: widget.page);
                    _app.open(apiGuideUrl(text.locale));
                  },
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }
}
