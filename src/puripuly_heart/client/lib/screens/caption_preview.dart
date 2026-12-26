import 'dart:math' as math;

import 'package:flutter/widgets.dart';

import '../captions/caption_slot_view.dart';
import '../captions/plan.dart';
import '../captions/renderer.dart';
import '../captions/scene.dart';
import '../ui/fonts.dart';

const captionGold = Color(0xffffd700);

const _said = {
  'ko': '오늘 어디 갈래?',
  'ja': '今日どこ行く？',
  'zh-CN': '今天去哪儿？',
  'en': 'Where to today?',
  'ru': 'Куда сегодня?',
};

const _spelled = {
  'ja': [('今日', 'きょう'), ('どこ', ''), ('行', 'い'), ('く？', '')],
  'ko': [
    ('오늘', 'oneul'),
    (' ', ''),
    ('어디', 'eodi'),
    (' ', ''),
    ('갈래?', 'gallae?'),
  ],
  'zh-CN': [('今天', 'jīntiān'), ('去', 'qù'), ('哪儿？', 'nǎr')],
};

StrutStyle _strut(TextStyle style) =>
    StrutStyle.fromTextStyle(style, forceStrutHeight: true);

class Spelled extends StatelessWidget {
  const Spelled(
    this.word,
    this.reading, {
    super.key,
    required this.size,
    required this.readingSize,
    required this.text,
    this.gap = 3,
  });

  static const _rise = .956;
  static const _tail = .237;

  static double _readingAt(double size, double readingSize, double gap) =>
      size * (_rise + .15) + readingSize * .84 + gap;

  static double heightOf(double size, double readingSize) =>
      _readingAt(size, readingSize, 3) + readingSize * _tail;

  final String word;
  final String reading;
  final double size;
  final double readingSize;
  final double gap;
  final Widget Function(String text, TextStyle style) text;

  @override
  Widget build(BuildContext context) => Stack(
    alignment: Alignment.topCenter,
    children: [
      Baseline(
        baseline: size * _rise,
        baselineType: TextBaseline.alphabetic,
        child: text(word, captionTextStyle(size)),
      ),
      if (reading.isNotEmpty)
        Baseline(
          baseline: _readingAt(size, readingSize, gap),
          baselineType: TextBaseline.alphabetic,
          child: text(reading, captionTextStyle(readingSize, height: 1.25)),
        ),
    ],
  );
}

class HeadsetCaption extends StatelessWidget {
  const HeadsetCaption({super.key, required this.lines, required this.read});

  static const _size = 76.0;
  static const _small = _size * .62;
  static const _gap = _small * .366;

  final List<String> lines;
  final Set<String> read;

  double get _large => lines.any(read.contains) ? _size * .9 : _size;

  double get height =>
      _height(lines.first, _large, .596, 1.136) +
      (lines.length > 1 ? _gap + _height(lines[1], _small, .72, 1.27) : 0);

  double _height(String language, double size, double share, double line) =>
      read.contains(language)
      ? Spelled.heightOf(size, size * share)
      : size * line;

  @override
  Widget build(BuildContext context) => Column(
    mainAxisSize: MainAxisSize.min,
    children: [
      _line(lines.first, _large, .596, 1.136),
      if (lines.length > 1) ...[
        const SizedBox(height: _gap),
        _line(lines[1], _small, .72, 1.27),
      ],
    ],
  );

  Widget _line(String language, double size, double share, double line) =>
      read.contains(language)
      ? Row(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            for (final (word, reading) in _spelled[language]!)
              Spelled(
                word,
                reading,
                size: size,
                readingSize: size * share,
                text: _outlined,
              ),
          ],
        )
      : _outlined(_said[language]!, captionTextStyle(size, height: line));

  static Widget _outlined(String text, TextStyle style) {
    Text layer(TextStyle style) =>
        Text(text, softWrap: false, style: style, strutStyle: _strut(style));
    return Stack(
      children: [
        layer(
          style.copyWith(
            foreground: Paint()
              ..style = PaintingStyle.stroke
              ..strokeWidth = _size * .076
              ..color = const Color(0xff000000),
          ),
        ),
        layer(style.copyWith(color: captionGold)),
      ],
    );
  }
}

class DesktopCaption extends StatelessWidget {
  const DesktopCaption({
    super.key,
    required this.lines,
    required this.read,
    required this.opacity,
    required this.widest,
  });

  static const textSize = 41.0;
  static const height = 163.0;
  static const _window = Size(1344, 336);

  final List<String> lines;
  final Set<String> read;
  final double opacity;
  final double widest;

  @override
  Widget build(BuildContext context) {
    final translated = lines.elementAtOrNull(1);
    final plan = CaptionPlanner().plan(
      CaptionScene(
        blocks: [
          CaptionBlock(
            Block(
              id: '',
              occupantKey: '',
              appearanceSeq: 0,
              channel: BlockChannel.peer,
              speakerStyle: SpeakerStyle.gold,
              blockVariant: BlockVariant.finalized,
              primaryText: _said[lines.first]!,
              primaryLanguage: lines.first,
              primaryReadings: _readings(lines.first),
              secondaryEnabled: translated != null,
              secondaryText: _said[translated] ?? '',
              secondaryLanguage: translated,
              secondaryReadings: _readings(translated),
            ),
          ),
        ],
      ),
      size: _window,
      editing: false,
      opacity: opacity,
      swapped: false,
    );
    final slot = plan.slots.single;
    final width = math.min(slot.width, widest);
    return SizedBox(
      width: width,
      height: plan.slotHeight,
      child: CaptionSlotView(
        plan: plan,
        slot: CaptionSlot(
          slot.block,
          main: slot.main,
          sub: slot.sub,
          width: width,
        ),
      ),
    );
  }

  List<ReadingSpan>? _readings(String? language) {
    if (!read.contains(language)) return null;
    var end = 0;
    return [
      for (final (word, reading) in _spelled[language]!)
        ReadingSpan(
          start: end,
          end: end += word.length,
          text: word,
          reading: reading.isEmpty ? null : reading,
        ),
    ];
  }
}
