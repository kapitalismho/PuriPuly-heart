import 'package:flutter/widgets.dart';

import '../core/protocol.dart';
import '../covers/preview_cover.dart';
import 'links.dart';
import 'model.dart';
import 'nav.dart';
import 'toasts.dart';

enum VoicePreview { notice, replay }

final class Preview extends ChangeNotifier {
  Preview(this._app) {
    _app.nav.addListener(_moved);
    _app.intro.addListener(_moved);
  }

  final AppModel _app;
  VoicePreview? _voice;
  bool _photoGuide = false;
  List<VoidCallback>? _steps;
  Place? _place;
  int _step = 0;

  bool get staged => _steps != null;

  void toggle() {
    if (staged) {
      _endStage();
    }
    if (_app.nav.top?.page is PreviewCover) {
      _app.nav.close();
    } else if (_app.nav.covers.isEmpty) {
      _app.nav.open(PreviewCover());
    }
  }

  void open(CoverPage page) {
    _app.core.rehearsing = true;
    _app.nav.open(page);
  }

  void intro(Intro intro) {
    _app.core.rehearsing = true;
    _app.nav.go(Place.dash, arrival: Arrival.still);
    _app.intro.value = intro;
  }

  void showVoice(VoicePreview preview) {
    _app.core.rehearsing = true;
    _voice = preview;
    _app.nav.go(Place.voice);
  }

  void voice({required VoidCallback notice, required VoidCallback replay}) {
    final wanted = _voice;
    _voice = null;
    switch (wanted) {
      case VoicePreview.notice:
        notice();
      case VoicePreview.replay:
        replay();
      case null:
    }
  }

  void showPhotoGuide() {
    _app.core.rehearsing = true;
    _photoGuide = true;
    _app.nav.go(Place.photo);
  }

  bool photo({required VoidCallback guide}) {
    if (!_photoGuide) {
      return false;
    }
    _photoGuide = false;
    guide();
    return true;
  }

  void dashboard() => _stage(Place.dash, [
    () => _say(0, '오늘 같이 뭐 하고 놀까?'),
    () => _say(0, '오늘 같이 뭐 하고 놀까?', 'What should we do together today?'),
    () => _say(1, _long),
    () => _say(
      1,
      _long,
      'What was the name of that world you mentioned earlier? '
      'I want to visit again but searching turns up nothing.',
    ),
    () {
      _say(null, '');
      _app.trouble.value = const Message(id: 'operation.failed', values: {});
    },
    () {
      _say(null, '');
      _app.core.notices.value = const [
        Notice(
          id: 'preview',
          message: Message(
            id: 'dashboard.managed_gemma_notice.downloading',
            values: {'percent': 42},
          ),
          tone: 'info',
          progressPercent: 42,
          working: true,
          action: null,
        ),
      ];
    },
  ]);

  static const _long = '아까 말한 그 월드 이름이 뭐였지? 다시 가보고 싶은데 검색해도 안 나오더라.';

  void _say(int? turn, String said, [String? translated]) {
    _app.core.notices.value = const [];
    _app.echo.value = null;
    _app.core.live.value = LiveState(
      self: turn == null
          ? null
          : LiveTurn(
              id: 'preview:$turn',
              source: LiveSource(text: said, language: 'ko'),
              translations: [
                if (translated != null)
                  LiveSource(text: translated, language: 'en'),
              ],
              status: LiveTurnStatus.active,
            ),
      peer: null,
      latest: turn == null ? null : LiveStateLatest.self,
      directLink: const [],
      voiceCommand: null,
    );
    _app.trouble.value = null;
  }

  void link() => _stage(Place.link, [
    () => _link(0),
    () => _link(0, say: 'direct_link.invite.copied'),
    () => _link(1),
    () => _link(1, say: 'direct_link.say.game_audio'),
    () => _link(2),
    () => _link(2, say: 'direct_link.say.network'),
    () => _link(3),
    () => _link(3, say: 'direct_link.say.uninvited'),
    () => _link(0, blocked: 'direct_link.room.unknown'),
  ]);

  void _link(int people, {String? say, String? blocked}) =>
      _app.core.directLink.value = DirectLinkState(
        available: true,
        active: true,
        mode: DirectLinkStateMode.manual,
        receiveRoute: DirectLinkStateReceiveRoute.direct,
        outgoingReady: true,
        noticeAccepted: true,
        people: [
          for (var index = 0; index < people; index++)
            LinkPerson(
              number: index + 1,
              name: const ['Milo', null, 'Lumi'][index],
              link: LinkPersonLink.direct,
              paletteIndex: index,
              note: null,
            ),
        ],
        canInvite: people < 3 && blocked == null,
        canLeave: people > 0,
        message: say == null ? null : Message(id: say, values: const {}),
        passing: false,
        blocked: blocked == null
            ? null
            : Message(id: blocked, values: const {}),
      );

  void captions() => _stage(Place.dash, [
    () {
      _at(Place.dash);
      _say(null, '');
      _captions('steamvr', 'hmd_not_found');
    },
    () {
      _at(Place.overlay);
      _captions('steamvr', 'hmd_not_found');
    },
    () => _captions('steamvr', 'openvr_dll_hash_mismatch'),
    () => _captions(
      'desktop',
      'runtime_crashed',
      recovery: CaptionsRecoveryId.retry,
    ),
    () => _captions(
      'desktop',
      'window_reveal_lost',
      recovery: CaptionsRecoveryId.reopen,
    ),
  ]);

  void _captions(String mode, String cause, {CaptionsRecoveryId? recovery}) {
    const off = CaptureTile(
      on: false,
      state: CaptureTileState.off,
      code: null,
      message: null,
      needs: null,
      localAlternative: false,
      retry: false,
    );
    final failure = Message(
      id: 'settings.overlay.status.failed_with_reason',
      values: {
        'status': const Message(
          id: 'settings.overlay.status.failed',
          values: {},
        ),
        'reason': Message(
          id: 'settings.overlay.failure.$cause',
          values: const {},
        ),
      },
    );
    Message advice(String part) => Message(
      id: 'settings.overlay.desktop.recovery.$part.${recovery!.value}',
      values: const {},
    );
    _app.core.settings.pretend({'overlay.mode': mode});
    _app.core.dashboard.value = DashboardState(
      talk: off,
      listen: off,
      translation: const Tile(
        on: false,
        state: TileState.off,
        code: null,
        message: null,
        needs: null,
      ),
      captions: Tile(
        on: true,
        state: TileState.warning,
        code: cause,
        message: failure,
        needs: null,
      ),
      directLinkActive: false,
    );
    _app.core.captions.value = CaptionsState(
      target: mode,
      effectiveTarget: null,
      lifecycle: 'failed',
      running: false,
      visible: false,
      failureCode: cause,
      recovery: recovery == null
          ? null
          : CaptionsRecovery(
              id: recovery,
              message: advice('message'),
              label: advice('action'),
            ),
      locked: false,
      canLock: false,
      calibration: null,
    );
    _app.core.notices.value = [
      Notice(
        id: 'overlay_failure',
        message: failure,
        tone: 'error',
        progressPercent: null,
        working: false,
        action: null,
      ),
    ];
  }

  void update() {
    _app.toasts.dismiss();
    _app.tellUpdate('9.9.9', repositoryUrl);
  }

  void star() {
    _app.toasts.dismiss();
    _app.askStar();
  }

  void error() => _app.toasts.show(
    Toast(
      id: 'preview:error',
      text: () => _app.text('operation.failed'),
      tone: ToastTone.warn,
      stay: const Duration(seconds: 8),
      priority: 2,
      action: () => _app.text('agent_chat.ask_puri'),
    ),
  );

  void next() {
    final steps = _steps!;
    _step = (_step + 1) % steps.length;
    steps[_step]();
  }

  void _stage(Place place, List<VoidCallback> steps) {
    _app.core.rehearsing = true;
    _app.nav.go(place);
    _steps = steps;
    _place = place;
    _step = 0;
    steps.first();
    notifyListeners();
  }

  void _at(Place place) {
    if (_app.nav.place != place) {
      _place = place;
      _app.nav.go(place);
    }
  }

  void _endStage() {
    _steps = null;
    _place = null;
    _app.trouble.value = null;
    _app.core.settings.pretend(const {});
    _app.core.link.refresh();
    notifyListeners();
    _release();
  }

  void _moved() {
    if (staged && _app.nav.place != _place) {
      _endStage();
    }
    if (_photoGuide && _app.nav.place != Place.photo) {
      _photoGuide = false;
    }
    _release();
  }

  bool get _done =>
      !staged &&
      _voice == null &&
      !_photoGuide &&
      _app.intro.value == null &&
      _app.nav.leaving.isEmpty &&
      _app.nav.covers.every((cover) => cover.page is PreviewCover);

  void _release() {
    if (_app.core.rehearsing && _done) {
      WidgetsBinding.instance.addPostFrameCallback((_) {
        if (_done) {
          _app.core.rehearsing = false;
        }
      });
    }
  }
}
