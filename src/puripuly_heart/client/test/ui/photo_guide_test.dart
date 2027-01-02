import 'dart:convert';
import 'dart:io';

import 'package:flutter/services.dart';
import 'package:flutter/widgets.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:puripuly_client/app/model.dart';
import 'package:puripuly_client/app/nav.dart';
import 'package:puripuly_client/app/shell.dart';
import 'package:puripuly_client/core/catalog.dart';
import 'package:puripuly_client/core/link.dart';
import 'package:puripuly_client/core/paths.dart';
import 'package:puripuly_client/core/protocol.dart';
import 'package:puripuly_client/covers/letter_cover.dart';
import 'package:puripuly_client/covers/photo_cover.dart';
import 'package:puripuly_client/ui/fit_text.dart';
import 'package:puripuly_client/ui/fonts.dart';
import 'package:puripuly_client/ui/kit.dart';
import 'package:puripuly_client/ui/photo_art.dart';
import 'package:puripuly_client/ui/press.dart';
import 'package:puripuly_client/ui/slab.dart';

SettingsValues _values({
  required bool photoEnabled,
  String route = 'managed',
  String selection = 'luna',
  String locale = 'en',
  String source = 'ko',
}) => SettingsValues(
  raw: {
    'locale': locale,
    'languages.source': source,
    'languages.target': 'en',
    'languages.peer_source': 'en',
    'languages.peer_target': source,
    'photo.enabled': photoEnabled,
    'photo.route': route,
    'photo.selection': selection,
    'photo.gemini_fallback': 'managed',
    'photo.delete_translated': false,
    'photo.base_url': 'http://127.0.0.1:11434/v1',
    'photo.model': '',
    'photo.coordinates': 'auto',
    'photo.extra_body_json': '{}',
  },
  audioInputDevice: '',
  audioInputHostApi: '',
  audioLoopbackTarget: '',
  chatboxActivationNoticeEnabled: true,
  chatboxCustomFormat: '',
  chatboxSource: ChatboxSource.off,
  clipboardEnabled: false,
  languagesPeerSource: 'en',
  languagesPeerTarget: source,
  languagesSecondarySource: '',
  languagesSecondaryTarget: '',
  languagesSource: source,
  languagesTarget: 'en',
  localLlmBaseUrl: '',
  localLlmExtraBodyJson: '{}',
  localLlmModel: '',
  locale: locale,
  oscConnection: const OscConnection(
    mode: OscConnectionMode.off,
    sendPort: 9000,
    receivePort: 9001,
  ),
  overlayBackgroundAlpha: .24,
  overlayCalibration: const Calibration(
    anchor: 'head_locked',
    distance: 1.1,
    offsetX: 0,
    offsetY: -.45,
    textScale: 1,
  ),
  overlayDesktopSize: 'medium',
  overlayMode: OverlayMode.steamvr,
  overlayPeerOriginalEnabled: true,
  overlaySwapCaptionLanguages: false,
  overlayTranslationEnabled: true,
  peerExpectedLanguages: const [],
  peerVadHangoverMs: 500,
  peerVadPreRollMs: 500,
  peerVadSpeechThreshold: .4,
  photoBaseUrl: 'http://127.0.0.1:11434/v1',
  photoCoordinates: 'auto',
  photoDeleteTranslated: false,
  photoEnabled: photoEnabled,
  photoExtraBodyJson: '{}',
  photoGeminiFallback: 'managed',
  photoModel: '',
  photoRoute: route,
  photoSelection: PhotoSelection.fromJson(selection),
  promptText: '',
  readingsJapaneseFurigana: false,
  readingsKoreanRomanization: false,
  readingsMandarinPinyin: false,
  recognitionPeer: 'local_cpu_auto',
  recognitionSelf: 'local_cpu_auto',
  selfVadSpeechThreshold: .3,
  sttCloudFreeTierProviders: const [],
  sttCustomEndpoint: '',
  sttCustomExtraJson: '{}',
  sttCustomModel: '',
  sttCustomRealtimeProfile: 'legacy',
  sttGpuDeviceId: 'auto',
  sttSpeakerDiarization: false,
  telemetryEnabled: false,
  translationConnection: 'managed',
  translationGpuDeviceId: 'auto',
  translationHttpExtensionId: '',
  translationQwenApiHost: '',
  translationQwenRegion: 'beijing',
  translationSelection: 'gemma4_26b_31b',
  vocabularyTerms: const [],
  voiceInputEnabled: false,
  voiceInputGuideSeen: false,
  voiceInputHand: VoiceHand.left,
  voiceInputHaptics: false,
  voiceInputSoundMuted: false,
  voiceInputSoundVolume: 70,
  vrcMicInterceptEnabled: false,
);

ChoicesState _choices({bool routeAvailable = true}) => ChoicesState(
  checked: true,
  fields: {
    'photo.selection': const FieldRule(
      applies: true,
      options: [
        Option(
          value: 'luna',
          name: 'GPT-6 Luna',
          selectable: true,
          available: true,
        ),
      ],
    ),
    'photo.route': FieldRule(
      applies: true,
      options: [
        Option(
          value: 'managed',
          name: 'Managed',
          selectable: true,
          available: routeAvailable,
          needs: routeAvailable
              ? null
              : const Need(kind: NeedKind.credential, id: 'openai_api_key'),
        ),
      ],
    ),
    'photo.gemini_fallback': const FieldRule(
      applies: true,
      options: [
        Option(
          value: 'managed',
          name: 'GPT-6 Luna',
          selectable: true,
          available: true,
        ),
      ],
    ),
    'photo.delete_translated': const FieldRule(applies: true),
  },
  calibration: const CalibrationChoices(
    anchors: [],
    distance: NumberRange(minimum: 0, maximum: 1),
    offsetStep: .1,
    textScales: [],
  ),
  gpuDiscovered: false,
  recentLanguages: const [],
);

Future<({AppModel app, File settings})> _mountPhoto(
  WidgetTester tester, {
  Directory? dir,
  bool photoEnabled = false,
  bool existingUpgraded = true,
  bool guideSeen = false,
  bool routeAvailable = true,
  bool panel = false,
  bool dark = false,
  String locale = 'en',
  String source = 'ko',
  int? remaining = 0,
}) async {
  final root = dir ?? Directory.systemTemp.createTempSync();
  if (dir == null) {
    addTearDown(() => root.deleteSync(recursive: true));
  }
  final settings = File('${root.path}/settings.json');
  if (existingUpgraded && !settings.existsSync()) {
    settings.writeAsStringSync(
      jsonEncode({
        'state': {
          'main_input_hint': {'first_launch_completed': true},
        },
      }),
    );
    File('${settings.path}.intro').writeAsStringSync('');
  }
  if (guideSeen) {
    File('${settings.path}.photo-guide').writeAsStringSync('');
  }
  final args = [if (panel) 'run-dashboard', '--config', settings.path];
  final app = AppModel(arguments: args);
  app.dark.value = dark;
  app.core.catalog.value = Catalog(locale);
  app.core.settings.receive(
    SettingsState(
      revision: 1,
      values: _values(
        photoEnabled: photoEnabled,
        locale: locale,
        source: source,
      ),
      withheld: const [],
    ),
  );
  app.core.choices.value = _choices(routeAvailable: routeAvailable);
  app.core.photo.value = PhotoState(
    route: 'managed',
    available: routeAvailable ? 'ready' : 'not_connected',
    remaining: remaining,
    allowance: 20,
    heliumRemaining: null,
    coordinates: null,
    canTestCoordinates: false,
    testing: false,
  );
  app.waiting.value = false;
  await tester.pumpWidget(AppWindow(model: app));
  app.nav.go(Place.photo);
  await tester.pump();
  await tester.pump(const Duration(milliseconds: 500));
  return (app: app, settings: settings);
}

Finder _key(String label) => find.byWidgetPredicate(
  (widget) => widget is KeyCap && widget.label == label,
);

Finder _slab(String label) =>
    find.byWidgetPredicate((widget) => widget is Slab && widget.label == label);

Finder _flatWord(String label) => find.byWidgetPredicate(
  (widget) => widget is FlatWord && widget.label == label,
);

void main() {
  setUpAll(() async {
    TestWidgetsFlutterBinding.ensureInitialized();
    await loadUiFonts();
  });

  testWidgets(
    'upgraded user sees guide once even with PHOTO off and unconfigured, then persists across restart',
    (tester) async {
      final dir = Directory.systemTemp.createTempSync();
      addTearDown(() => dir.deleteSync(recursive: true));

      final (:app, :settings) = await _mountPhoto(
        tester,
        dir: dir,
        photoEnabled: false,
        existingUpgraded: true,
        routeAvailable: false,
        remaining: 0,
      );

      expect(app.nav.top?.page, isA<PhotoGuideCover>());
      expect(app.photoGuideSeen.value, isFalse);
      expect(app.core.settings.flag('photo.enabled'), isFalse);

      await tester.tap(_flatWord('Skip'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));

      expect(app.nav.covers, isEmpty);
      expect(app.photoGuideSeen.value, isTrue);
      expect(File('${settings.path}.photo-guide').existsSync(), isTrue);
      expect(app.core.settings.flag('photo.enabled'), isFalse);
      expect(app.core.settings.text('photo.route'), 'managed');

      app.nav.go(Place.hub);
      await tester.pump(const Duration(milliseconds: 400));
      app.nav.go(Place.photo);
      await tester.pump(const Duration(milliseconds: 500));
      expect(app.nav.covers, isEmpty);

      app.core.catalog.value = Catalog('zh-CN');
      await tester.pump(const Duration(milliseconds: 400));
      expect(app.nav.covers, isEmpty);

      await tester.pumpWidget(const SizedBox.shrink());
      await tester.pump();

      final restarted = await _mountPhoto(
        tester,
        dir: dir,
        photoEnabled: true,
        existingUpgraded: true,
        locale: 'zh-CN',
      );
      expect(restarted.app.photoGuideSeen.value, isTrue);
      expect(restarted.app.nav.covers, isEmpty);
    },
  );

  testWidgets(
    'manual replay works with PHOTO off, exhausted, and leaves settings untouched',
    (tester) async {
      final (:app, settings: _) = await _mountPhoto(
        tester,
        photoEnabled: false,
        guideSeen: true,
        routeAvailable: false,
        remaining: 0,
      );

      expect(app.nav.covers, isEmpty);

      await tester.tap(_slab('How to use'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 300));
      expect(app.nav.top?.page, isA<PhotoGuideCover>());
      expect(app.nav.covers.length, 1);

      await tester.tap(
        find.byWidgetPredicate(
          (widget) =>
              widget is Semantics &&
              widget.properties.label == '3. Pull with Left Grip within 10s',
        ),
      );
      await tester.pump(const Duration(milliseconds: 200));
      expect(
        find.byWidgetPredicate((w) => w is FitText && w.text == '3 / 4'),
        findsOneWidget,
      );
      expect(_key('Pause'), findsOneWidget);

      await tester.tap(_key('Got it'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));
      expect(app.nav.covers, isEmpty);
      expect(app.core.settings.flag('photo.enabled'), isFalse);
      expect(app.core.settings.text('photo.route'), 'managed');
    },
  );

  testWidgets(
    'playback controls step, pause, resume, replay, and Escape closes cleanly',
    (tester) async {
      final (:app, :settings) = await _mountPhoto(
        tester,
        photoEnabled: true,
        guideSeen: false,
      );

      expect(app.nav.top?.page, isA<PhotoGuideCover>());
      expect(
        find.byWidgetPredicate((w) => w is FitText && w.text == '1 / 4'),
        findsOneWidget,
      );

      await tester.tap(_key('Pause'));
      await tester.pump();
      expect(_key('Play'), findsOneWidget);

      await tester.tap(_slab('Next step'));
      await tester.pump(const Duration(milliseconds: 200));
      expect(
        find.byWidgetPredicate((w) => w is FitText && w.text == '2 / 4'),
        findsOneWidget,
      );

      await tester.sendKeyEvent(LogicalKeyboardKey.pageDown);
      await tester.pump(const Duration(milliseconds: 200));
      expect(
        find.byWidgetPredicate((w) => w is FitText && w.text == '3 / 4'),
        findsOneWidget,
      );

      await tester.tap(_slab('Previous step'));
      await tester.pump(const Duration(milliseconds: 200));
      expect(
        find.byWidgetPredicate((w) => w is FitText && w.text == '2 / 4'),
        findsOneWidget,
      );

      await tester.tap(_key('Replay'));
      await tester.pump();
      expect(
        find.byWidgetPredicate((w) => w is FitText && w.text == '1 / 4'),
        findsOneWidget,
      );
      expect(_key('Pause'), findsOneWidget);

      await tester.pump(const Duration(seconds: 15));
      expect(
        find.byWidgetPredicate((w) => w is FitText && w.text == '4 / 4'),
        findsOneWidget,
      );

      await tester.sendKeyEvent(LogicalKeyboardKey.escape);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));
      expect(app.nav.covers, isEmpty);
      expect(File('${settings.path}.photo-guide').existsSync(), isTrue);
    },
  );

  testWidgets(
    'step captions fade through zero together on autoplay and rapid jumps',
    (tester) async {
      final (:app, settings: _) = await _mountPhoto(tester);

      final bodies = {
        for (var i = 1; i <= 4; i++)
          app.text('settings.photo.guide.step$i.body'),
      };
      double caption(int step) {
        final group = find.byKey(ValueKey('en:${step - 1}'));
        expect(
          find.byWidgetPredicate(
            (w) => w is FitText && bodies.contains(w.text),
          ),
          findsOneWidget,
        );
        for (final field in ['title', 'body']) {
          final value = app.text('settings.photo.guide.step$step.$field');
          expect(
            find.descendant(
              of: group,
              matching: find.byWidgetPredicate(
                (w) => w is FitText && w.text == value,
              ),
            ),
            findsOneWidget,
          );
        }
        final fade = tester.widget<FadeTransition>(
          find.ancestor(of: group, matching: find.byType(FadeTransition)).first,
        );
        return fade.opacity.value;
      }

      Future<void> jump(int step) async {
        final title = app.text('settings.photo.guide.step$step.title');
        await tester.tap(
          find.byWidgetPredicate(
            (w) => w is Pressable && w.label == '$step. $title',
          ),
        );
        await tester.pump();
      }

      await tester.pump();
      expect(caption(1), 1);
      await tester.pump(const Duration(milliseconds: 3600));
      await tester.pump(const Duration(milliseconds: 65));
      expect(caption(1), inExclusiveRange(0, 1));
      await tester.pump(const Duration(milliseconds: 66));
      expect(caption(2), 0);
      await tester.pump(const Duration(milliseconds: 65));
      expect(caption(2), inExclusiveRange(0, 1));
      await tester.pump(const Duration(milliseconds: 65));
      expect(caption(2), 1);

      await jump(4);
      await tester.pump(const Duration(milliseconds: 50));
      expect(caption(2), inExclusiveRange(0, 1));
      await jump(1);
      await tester.pump(const Duration(milliseconds: 81));
      expect(caption(1), 0);
      await tester.pump(const Duration(milliseconds: 60));
      expect(caption(1), inExclusiveRange(0, 1));
      await jump(3);
      await tester.pump(const Duration(milliseconds: 131));
      expect(caption(3), 0);
      await tester.pump(const Duration(milliseconds: 130));
      expect(caption(3), 1);
    },
  );

  testWidgets(
    'renders cleanly across all 5 locales, dark mode, small window, and SteamVR panel',
    (tester) async {
      tester.view.physicalSize = const Size(640, 480);
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.reset);

      for (final (locale, dark, panel) in [
        ('en', false, false),
        ('ko', true, false),
        ('ja', false, false),
        ('zh-CN', true, false),
        ('ru', false, true),
      ]) {
        final (:app, settings: _) = await _mountPhoto(
          tester,
          photoEnabled: true,
          guideSeen: false,
          locale: locale,
          dark: dark,
          panel: panel,
        );
        expect(app.nav.top?.page, isA<PhotoGuideCover>());
        for (var step = 0; step < 4; step++) {
          await tester.pump(const Duration(milliseconds: 3600));
          expect(tester.takeException(), isNull);
        }
        await tester.sendKeyEvent(LogicalKeyboardKey.escape);
        await tester.pump(const Duration(milliseconds: 400));
        expect(app.nav.covers, isEmpty);
        expect(tester.takeException(), isNull);
        await tester.pumpWidget(const SizedBox.shrink());
        await tester.pump();
      }
    },
  );

  testWidgets(
    'new user finishing first run sees photo guide once without resetting onboarding',
    (tester) async {
      final dir = Directory.systemTemp.createTempSync();
      addTearDown(() => dir.deleteSync(recursive: true));
      final settings = File('${dir.path}/settings.json');
      final app = AppModel(arguments: ['--config', settings.path]);
      expect(app.newcomer, isTrue);
      expect(app.photoGuideSeen.value, isFalse);

      app.intro.value = null;
      app.core.catalog.value = Catalog('en');
      app.core.settings.receive(
        SettingsState(
          revision: 1,
          values: _values(photoEnabled: true),
          withheld: const [],
        ),
      );
      app.core.choices.value = _choices();
      app.waiting.value = false;
      await tester.pumpWidget(AppWindow(model: app));
      app.nav.go(Place.photo);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));

      expect(app.nav.top?.page, isA<PhotoGuideCover>());
      expect(app.intro.value, isNull);

      await tester.tap(_key('Got it'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));
      expect(app.nav.covers, isEmpty);
      expect(app.photoGuideSeen.value, isTrue);
      expect(app.intro.value, isNull);
    },
  );

  testWidgets(
    'marker file write failure still suppresses repeat popup in the same session',
    (tester) async {
      final dir = Directory.systemTemp.createTempSync();
      addTearDown(() => dir.deleteSync(recursive: true));
      final settings = File('${dir.path}/settings.json');
      Directory('${settings.path}.photo-guide').createSync(recursive: true);

      final (:app, settings: _) = await _mountPhoto(
        tester,
        dir: dir,
        photoEnabled: true,
        existingUpgraded: true,
      );

      expect(app.nav.top?.page, isA<PhotoGuideCover>());

      await tester.tap(_key('Got it'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));

      expect(tester.takeException(), isNull);
      expect(app.nav.covers, isEmpty);
      expect(app.photoGuideSeen.value, isTrue);

      app.nav.go(Place.hub);
      await tester.pump(const Duration(milliseconds: 300));
      app.nav.go(Place.photo);
      await tester.pump(const Duration(milliseconds: 500));
      expect(app.nav.covers, isEmpty);
    },
  );

  testWidgets('separate config profiles isolate photo guide seen state', (
    tester,
  ) async {
    final first = await _mountPhoto(
      tester,
      photoEnabled: true,
      existingUpgraded: true,
    );
    expect(first.app.nav.top?.page, isA<PhotoGuideCover>());

    await tester.tap(_key('Got it'));
    await tester.pump();
    await tester.pump(const Duration(milliseconds: 400));
    expect(File('${first.settings.path}.photo-guide').existsSync(), isTrue);

    await tester.pumpWidget(const SizedBox.shrink());
    await tester.pump();

    final second = await _mountPhoto(
      tester,
      photoEnabled: true,
      existingUpgraded: true,
    );
    expect(second.app.photoGuideSeen.value, isFalse);
    expect(second.app.nav.top?.page, isA<PhotoGuideCover>());
    expect(File('${second.settings.path}.photo-guide').existsSync(), isFalse);
  });

  testWidgets(
    'desktop dismissal prevents duplicate auto-open in an already-open SteamVR panel',
    (tester) async {
      final dir = Directory.systemTemp.createTempSync();
      addTearDown(() => dir.deleteSync(recursive: true));
      final settings = File('${dir.path}/settings.json');
      settings.writeAsStringSync(
        jsonEncode({
          'state': {
            'main_input_hint': {'first_launch_completed': true},
          },
        }),
      );
      File('${settings.path}.intro').writeAsStringSync('');

      final desktop = AppModel(arguments: ['--config', settings.path]);
      final steamvr = AppModel(
        arguments: ['run-dashboard', '--config', settings.path],
      );
      expect(desktop.photoGuideSeen.value, isFalse);
      expect(steamvr.photoGuideSeen.value, isFalse);

      desktop.markPhotoGuideSeen();
      expect(desktop.photoGuideSeen.value, isTrue);
      expect(File('${settings.path}.photo-guide').existsSync(), isTrue);

      steamvr.core.catalog.value = Catalog('en');
      steamvr.core.settings.receive(
        SettingsState(
          revision: 1,
          values: _values(photoEnabled: true),
          withheld: const [],
        ),
      );
      steamvr.core.choices.value = _choices();
      steamvr.waiting.value = false;
      await tester.pumpWidget(AppWindow(model: steamvr));
      steamvr.nav.go(Place.photo);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));

      expect(steamvr.photoGuideSeen.value, isTrue);
      expect(steamvr.nav.covers, isEmpty);
    },
  );

  testWidgets(
    'Escape marks guide seen immediately and rapid re-entry does not duplicate cover',
    (tester) async {
      final (:app, :settings) = await _mountPhoto(
        tester,
        photoEnabled: true,
        guideSeen: false,
      );
      expect(app.nav.top?.page, isA<PhotoGuideCover>());

      await tester.sendKeyEvent(LogicalKeyboardKey.escape);
      await tester.pump(const Duration(milliseconds: 40));

      expect(app.photoGuideSeen.value, isTrue);
      expect(File('${settings.path}.photo-guide').existsSync(), isTrue);

      app.nav.go(Place.hub);
      await tester.pump(const Duration(milliseconds: 40));
      app.nav.go(Place.photo);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));

      expect(app.nav.covers, isEmpty);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'rapid page switching and intermediate animation frames dispose cleanly',
    (tester) async {
      final (:app, settings: _) = await _mountPhoto(
        tester,
        photoEnabled: true,
        guideSeen: false,
      );
      expect(app.nav.top?.page, isA<PhotoGuideCover>());

      for (var ms = 0; ms <= 14600; ms += 100) {
        await tester.pump(const Duration(milliseconds: 100));
        expect(tester.takeException(), isNull);
      }

      await tester.tap(_key('Replay'));
      await tester.pump(const Duration(milliseconds: 120));
      app.nav.go(Place.hub);
      await tester.pump(const Duration(milliseconds: 50));
      app.nav.go(Place.photo);
      await tester.pump(const Duration(milliseconds: 50));
      await tester.tap(_slab('How to use'));
      await tester.pump(const Duration(milliseconds: 100));
      app.nav.go(Place.dash);
      await tester.pump(const Duration(milliseconds: 300));

      expect(app.nav.covers, isEmpty);
      expect(tester.takeException(), isNull);
    },
  );

  testWidgets(
    'preview mode never writes marker and releases rehearsing on close or early leave',
    (tester) async {
      final dir = Directory.systemTemp.createTempSync();
      addTearDown(() => dir.deleteSync(recursive: true));
      final settings = File('${dir.path}/settings.json');
      settings.writeAsStringSync(
        jsonEncode({
          'state': {
            'main_input_hint': {'first_launch_completed': true},
          },
        }),
      );
      File('${settings.path}.intro').writeAsStringSync('');

      final app = AppModel(
        arguments: ['--debug-ui-preview', '--config', settings.path],
      );
      app.core.catalog.value = Catalog('en');
      app.waiting.value = false;
      await tester.pumpWidget(AppWindow(model: app));

      app.preview!.showPhotoGuide();
      expect(app.core.rehearsing, isTrue);
      app.nav.go(Place.dash);
      await tester.pump();
      await tester.pump();
      expect(app.core.rehearsing, isFalse);

      app.core.settings.receive(
        SettingsState(
          revision: 1,
          values: _values(photoEnabled: true),
          withheld: const [],
        ),
      );
      app.core.choices.value = _choices();
      app.preview!.showPhotoGuide();
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));

      expect(app.nav.top?.page, isA<PhotoGuideCover>());
      expect(app.core.rehearsing, isTrue);

      await tester.tap(_key('Got it'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));
      await tester.pump();

      expect(app.nav.covers, isEmpty);
      expect(app.core.rehearsing, isFalse);
      expect(app.photoGuideSeen.value, isFalse);
      expect(File('${settings.path}.photo-guide').existsSync(), isFalse);
    },
  );

  testWidgets(
    'photo screen opened while shut waits until intro closes before auto-opening guide',
    (tester) async {
      final dir = Directory.systemTemp.createTempSync();
      addTearDown(() => dir.deleteSync(recursive: true));
      final settings = File('${dir.path}/settings.json');
      settings.writeAsStringSync(
        jsonEncode({
          'state': {
            'main_input_hint': {'first_launch_completed': true},
          },
        }),
      );
      File('${settings.path}.intro').writeAsStringSync('');

      final app = AppModel(arguments: ['--config', settings.path]);
      app.core.catalog.value = Catalog('en');
      app.core.settings.receive(
        SettingsState(
          revision: 1,
          values: _values(photoEnabled: true),
          withheld: const [],
        ),
      );
      app.core.choices.value = _choices();
      app.waiting.value = false;
      app.intro.value = Intro.returning;
      await tester.pumpWidget(AppWindow(model: app));
      app.nav.go(Place.photo);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));

      expect(app.nav.covers, isEmpty);

      app.intro.value = null;
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));

      expect(app.nav.top?.page, isA<PhotoGuideCover>());
    },
  );

  test('scene 4 sample matches target source language when bundled and falls back cleanly', () {
    final enKo = resolvePhotoGuideSample(Catalog('en'), 'ko');
    expect(enKo.matchedTarget, isTrue);
    expect(enKo.translatedLocale, 'ko');
    expect(enKo.translated, Catalog('ko')('settings.photo.sample_sign'));
    expect(enKo.originalLocale, 'ja');
    expect(enKo.original, isNot(enKo.translated));

    final enJa = resolvePhotoGuideSample(Catalog('en'), 'ja');
    expect(enJa.matchedTarget, isTrue);
    expect(enJa.translatedLocale, 'ja');
    expect(enJa.translated, Catalog('ja')('settings.photo.sample_sign'));
    expect(enJa.originalLocale, 'ko');
    expect(enJa.original, isNot(enJa.translated));

    final jaZh = resolvePhotoGuideSample(Catalog('ja'), 'zh-CN');
    expect(jaZh.matchedTarget, isTrue);
    expect(jaZh.translatedLocale, 'zh-CN');
    expect(jaZh.translated, Catalog('zh-CN')('settings.photo.sample_sign'));
    expect(jaZh.originalLocale, 'ja');

    final zhRu = resolvePhotoGuideSample(Catalog('zh-CN'), 'ru');
    expect(zhRu.matchedTarget, isTrue);
    expect(zhRu.translatedLocale, 'ru');
    expect(zhRu.translated, Catalog('ru')('settings.photo.sample_sign'));

    final koEn = resolvePhotoGuideSample(Catalog('ko'), 'en-US');
    expect(koEn.matchedTarget, isTrue);
    expect(koEn.translatedLocale, 'en');
    expect(koEn.translated, Catalog('en')('settings.photo.sample_sign'));

    final enFr = resolvePhotoGuideSample(Catalog('en'), 'fr');
    expect(enFr.matchedTarget, isFalse);
    expect(enFr.translatedLocale, 'en');
    expect(enFr.translated, Catalog('en')('settings.photo.sample_sign'));

    final enZhTw = resolvePhotoGuideSample(Catalog('en'), 'zh-TW');
    expect(enZhTw.matchedTarget, isFalse);
    expect(enZhTw.translatedLocale, 'en');

    final jaFr = resolvePhotoGuideSample(Catalog('ja'), 'fr');
    expect(jaFr.matchedTarget, isFalse);
    expect(jaFr.translatedLocale, 'ja');
    expect(jaFr.originalLocale, 'ko');
    expect(jaFr.original, isNot(jaFr.translated));

    final empty = resolvePhotoGuideSample(Catalog('en'), '');
    expect(empty.matchedTarget, isFalse);
    expect(empty.translatedLocale, 'en');
  });

  testWidgets(
    'scene 4 painter uses live source language sample and updates with settings',
    (tester) async {
      final (:app, settings: _) = await _mountPhoto(
        tester,
        photoEnabled: true,
        guideSeen: false,
        locale: 'en',
        source: 'ko',
      );
      expect(app.nav.top?.page, isA<PhotoGuideCover>());

      PhotoGuideStagePainter stagePainter() {
        final paint = tester.widget<CustomPaint>(
          find.byWidgetPredicate(
            (widget) =>
                widget is CustomPaint &&
                widget.painter is PhotoGuideStagePainter,
          ),
        );
        return paint.painter! as PhotoGuideStagePainter;
      }

      var painter = stagePainter();
      expect(painter.selfCode, 'ko');
      expect(painter.selfLanguage, 'Korean');
      expect(painter.sample.matchedTarget, isTrue);
      expect(painter.sample.translatedLocale, 'ko');
      expect(painter.sample.translated, '어서 오세요');

      app.core.settings.receive(
        SettingsState(
          revision: 2,
          values: _values(photoEnabled: true, locale: 'en', source: 'fr'),
          withheld: const [],
        ),
      );
      await tester.pump();

      painter = stagePainter();
      expect(painter.selfCode, 'fr');
      expect(painter.selfLanguage, 'French');
      expect(painter.sample.matchedTarget, isFalse);
      expect(painter.sample.translatedLocale, 'en');

      app.core.settings.receive(
        SettingsState(
          revision: 3,
          values: _values(photoEnabled: true, locale: 'en', source: ''),
          withheld: const [],
        ),
      );
      await tester.pump();

      painter = stagePainter();
      expect(painter.selfCode, '');
      expect(painter.selfLanguage, '–');
    },
  );

  testWidgets(
    'closeIntro opening LetterCover retries photo guide cleanly after LetterCover dismiss',
    (tester) async {
      final dir = Directory.systemTemp.createTempSync();
      addTearDown(() => dir.deleteSync(recursive: true));
      final settings = File('${dir.path}/settings.json');
      settings.writeAsStringSync(
        jsonEncode({
          'state': {
            'main_input_hint': {'first_launch_completed': true},
          },
        }),
      );
      File('${settings.path}.intro').writeAsStringSync('');

      final app = AppModel(arguments: ['--config', settings.path]);
      app.markDrawableForTest();
      app.core.app.value = AppState(
        phase: AppStatePhase.ready,
        coreVersion: '3.1.1',
        instanceId: 'test',
        attended: true,
        logDirectory: dir.path,
      );
      app.core.catalog.value = Catalog('en');
      app.core.settings.receive(
        SettingsState(
          revision: 1,
          values: _values(photoEnabled: true),
          withheld: const [],
        ),
      );
      app.core.choices.value = _choices();
      app.intro.value = Intro.returning;
      app.waiting.value = false;
      app.core.launch.value = const LaunchState(
        firstRun: false,
        founderLetter: true,
        update: null,
        starPrompt: false,
      );

      await tester.pumpWidget(AppWindow(model: app));
      app.nav.go(Place.photo);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));

      expect(app.nav.covers, isEmpty);

      app.closeIntro();
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));

      expect(app.intro.value, isNull);
      expect(app.waiting.value, isFalse);
      expect(app.nav.covers.length, 1);
      expect(app.nav.top?.page, isA<LetterCover>());

      await tester.sendKeyEvent(LogicalKeyboardKey.escape);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 500));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 200));

      expect(app.nav.covers.length, 1);
      expect(app.nav.top?.page, isA<PhotoGuideCover>());
      expect(app.photoGuideSeen.value, isFalse);

      await tester.tap(_key('Got it'));
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));
      expect(app.nav.covers, isEmpty);
      expect(app.photoGuideSeen.value, isTrue);
      expect(File('${settings.path}.photo-guide').existsSync(), isTrue);
    },
  );

  testWidgets(
    'leaving Photo or marking seen while blocked by LetterCover cancels pending auto-open',
    (tester) async {
      Future<AppModel> blockedPhoto(Directory dir) async {
        final settings = File('${dir.path}/settings.json');
        settings.writeAsStringSync(
          jsonEncode({
            'state': {
              'main_input_hint': {'first_launch_completed': true},
            },
          }),
        );
        File('${settings.path}.intro').writeAsStringSync('');
        final app = AppModel(arguments: ['--config', settings.path]);
        app.markDrawableForTest();
        app.core.app.value = AppState(
          phase: AppStatePhase.ready,
          coreVersion: '3.1.1',
          instanceId: 'test',
          attended: true,
          logDirectory: dir.path,
        );
        app.core.catalog.value = Catalog('en');
        app.core.settings.receive(
          SettingsState(
            revision: 1,
            values: _values(photoEnabled: true),
            withheld: const [],
          ),
        );
        app.core.choices.value = _choices();
        app.intro.value = Intro.returning;
        app.waiting.value = false;
        app.core.launch.value = const LaunchState(
          firstRun: false,
          founderLetter: true,
          update: null,
          starPrompt: false,
        );
        await tester.pumpWidget(AppWindow(model: app));
        app.nav.go(Place.photo);
        await tester.pump();
        app.closeIntro();
        await tester.pump();
        await tester.pump(const Duration(milliseconds: 500));
        expect(app.nav.top?.page, isA<LetterCover>());
        return app;
      }

      final leaveDir = Directory.systemTemp.createTempSync();
      addTearDown(() => leaveDir.deleteSync(recursive: true));
      final leavingApp = await blockedPhoto(leaveDir);

      leavingApp.nav.close();
      await tester.pump(const Duration(milliseconds: 500));
      leavingApp.nav.go(Place.hub);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 400));

      expect(leavingApp.nav.place, Place.hub);
      expect(leavingApp.nav.covers, isEmpty);
      expect(leavingApp.photoGuideSeen.value, isFalse);

      await tester.pumpWidget(const SizedBox.shrink());
      await tester.pump();

      final seenDir = Directory.systemTemp.createTempSync();
      addTearDown(() => seenDir.deleteSync(recursive: true));
      final seenApp = await blockedPhoto(seenDir);

      seenApp.markPhotoGuideSeen();
      await tester.sendKeyEvent(LogicalKeyboardKey.escape);
      await tester.pump();
      await tester.pump(const Duration(milliseconds: 600));
      await tester.pump();

      expect(seenApp.nav.place, Place.photo);
      expect(seenApp.nav.covers, isEmpty);
      expect(seenApp.photoGuideSeen.value, isTrue);
    },
  );

  test('watcher keeps photoGuideSeen monotonic across dual-client update, deletion, replacement, and restart', () async {
    TestWidgetsFlutterBinding.ensureInitialized();
    const channel = MethodChannel('puripuly/window');
    TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
        .setMockMethodCallHandler(channel, (_) async => null);
    addTearDown(
      () => TestDefaultBinaryMessengerBinding.instance.defaultBinaryMessenger
          .setMockMethodCallHandler(channel, null),
    );

    final dir = Directory.systemTemp.createTempSync();
    final settings = File('${dir.path}/settings.json');
    settings.writeAsStringSync(
      jsonEncode({
        'state': {
          'main_input_hint': {'first_launch_completed': true},
        },
      }),
    );
    File('${settings.path}.intro').writeAsStringSync('');
    final marker = File('${settings.path}.photo-guide');

    final active = <AppModel>[];
    addTearDown(() async {
      for (final app in active) {
        await app.leave();
      }
      if (dir.existsSync()) {
        dir.deleteSync(recursive: true);
      }
    });

    Future<bool> waitUntil(
      bool Function() check, {
      Duration timeout = const Duration(seconds: 3),
    }) async {
      final deadline = DateTime.now().add(timeout);
      while (!check()) {
        if (DateTime.now().isAfter(deadline)) {
          return false;
        }
        await Future<void>.delayed(const Duration(milliseconds: 25));
      }
      return true;
    }

    final desktop = AppModel(arguments: ['--config', settings.path]);
    final steamvr = AppModel(
      arguments: ['run-dashboard', '--config', settings.path],
    );
    active.addAll([desktop, steamvr]);
    desktop.core.phase.value = LinkPhase.ready;
    steamvr.core.phase.value = LinkPhase.ready;
    await Future<void>.delayed(const Duration(milliseconds: 80));

    expect(desktop.photoGuideSeen.value, isFalse);
    expect(steamvr.photoGuideSeen.value, isFalse);

    desktop.markPhotoGuideSeen();
    expect(marker.existsSync(), isTrue);
    expect(await waitUntil(() => steamvr.photoGuideSeen.value), isTrue);

    marker.deleteSync();
    await Future<void>.delayed(const Duration(milliseconds: 250));
    expect(desktop.photoGuideSeen.value, isTrue);
    expect(steamvr.photoGuideSeen.value, isTrue);

    final afterDeleteRestart = AppModel(arguments: ['--config', settings.path]);
    expect(afterDeleteRestart.photoGuideSeen.value, isFalse);

    final freshWatcher = AppModel(
      arguments: ['run-dashboard', '--config', settings.path],
    );
    active.add(freshWatcher);
    freshWatcher.core.phase.value = LinkPhase.ready;
    await Future<void>.delayed(const Duration(milliseconds: 80));
    expect(freshWatcher.photoGuideSeen.value, isFalse);

    final staged = File('${dir.path}/photo-guide.tmp')..writeAsStringSync('');
    staged.renameSync(marker.path);
    expect(await waitUntil(() => freshWatcher.photoGuideSeen.value), isTrue);

    marker.deleteSync();
    final replacement = File('${dir.path}/photo-guide-2.tmp')
      ..writeAsStringSync('');
    replacement.renameSync(marker.path);
    await Future<void>.delayed(const Duration(milliseconds: 250));
    expect(desktop.photoGuideSeen.value, isTrue);
    expect(steamvr.photoGuideSeen.value, isTrue);
    expect(freshWatcher.photoGuideSeen.value, isTrue);

    final afterReplaceRestart = AppModel(
      arguments: ['--config', settings.path],
    );
    expect(afterReplaceRestart.photoGuideSeen.value, isTrue);
  });

  test(
    'all five i18n bundles define identical photo guide keys and placeholders',
    () {
      Map<String, Object?> read(String locale) => jsonDecode(
        File('${sharedData.path}/i18n/$locale.json').readAsStringSync(),
      ) as Map<String, Object?>;

      Set<String> placeholders(String value) =>
          RegExp(r'\{(\w+)\}')
              .allMatches(value)
              .map((match) => match[1]!)
              .toSet();

      final english = read('en');
      final base = english.keys
          .where((key) => key.startsWith('settings.photo.guide.'))
          .toSet();
      expect(base.length, greaterThanOrEqualTo(32));
      expect(base, contains('settings.photo.guide.art.folder'));
      expect(base, contains('settings.photo.guide.art.demo'));

      for (final locale in appLocales) {
        final bundle = read(locale);
        final keys = bundle.keys
            .where((key) => key.startsWith('settings.photo.guide.'))
            .toSet();
        expect(keys, base, reason: 'locale $locale mismatch');
        for (final key in keys) {
          final value = bundle[key]! as String;
          expect(value.trim(), isNotEmpty);
          expect(
            placeholders(value),
            placeholders(english[key]! as String),
            reason: 'locale $locale placeholder mismatch for $key',
          );
        }
      }
    },
  );
}
