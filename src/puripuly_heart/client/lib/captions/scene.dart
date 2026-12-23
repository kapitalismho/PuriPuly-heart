import 'package:flutter/painting.dart';

import 'reading_text.dart';
import 'renderer.dart';

final class CaptionText {
  const CaptionText({
    required this.text,
    required this.shown,
    this.cjk = false,
    this.annotated = false,
    this.runs = const [],
  });

  factory CaptionText._read(
    String raw, {
    required String? language,
    required String? alias,
    required bool? eligible,
    required List<ReadingSpan>? readings,
  }) {
    final text = raw.trim();
    final shown = alias?.trim() ?? text;
    final runs = _fragment(readings, alias ?? raw, shown);
    final read = runs.any((run) => run.$2 != null);
    final annotated = (eligible ?? false) || read;
    return CaptionText(
      text: text,
      shown: annotated ? shown : text,
      cjk:
          _cjkLanguages.contains(
            language?.trim().toLowerCase().split(_subtag).first,
          ) ||
          text.runes.any(isCjk),
      annotated: annotated,
      runs: read ? runs : const [],
    );
  }

  final String text;
  final String shown;
  final bool cjk;
  final bool annotated;
  final List<ReadingRun> runs;

  static final _subtag = RegExp('[-_]');
  static const _cjkLanguages = {
    'ko',
    'kor',
    'ja',
    'jpn',
    'zh',
    'zho',
    'chi',
    'cmn',
    'yue',
  };

  static List<ReadingRun> _fragment(
    List<ReadingSpan>? spans,
    String raw,
    String shown,
  ) {
    if (spans == null) {
      return const [];
    }
    final start = raw.indexOf(shown);
    final end = start + shown.length;
    final runs = <ReadingRun>[];
    var offset = 0;
    for (final span in spans) {
      final text = span.text;
      final left = offset;
      offset += text.length;
      if (offset <= start || left >= end) {
        continue;
      }
      runs.add(
        left >= start && offset <= end
            ? (text, span.reading)
            : (
                text.substring(
                  left < start ? start - left : 0,
                  offset > end ? end - left : null,
                ),
                null,
              ),
      );
    }
    return runs;
  }
}

bool isCjk(int rune) =>
    rune >= 0x1100 && rune <= 0x11FF ||
    rune >= 0x3040 && rune <= 0x30FF ||
    rune >= 0x3400 && rune <= 0x4DBF ||
    rune >= 0x4E00 && rune <= 0x9FFF ||
    rune >= 0xAC00 && rune <= 0xD7AF ||
    rune >= 0xF900 && rune <= 0xFAFF;

final class CaptionBlock {
  CaptionBlock(Block block, {int? expiry})
    : id = block.id,
      occupant = block.occupantKey,
      order = block.appearanceSeq,
      peer = block.channel == BlockChannel.peer,
      active = block.blockVariant != BlockVariant.finalized,
      bilingual = block.secondaryEnabled,
      color = block.channel == BlockChannel.peer
          ? switch (block.speakerStyle) {
              SpeakerStyle.gold => const Color(0xFFFFD700),
              SpeakerStyle.cyan => const Color(0xFF40DBFF),
              SpeakerStyle.coral => const Color(0xFFFF7F5C),
              SpeakerStyle.blue => const Color(0xFF7593FF),
              SpeakerStyle.gray || null => const Color(0xFFB4B4B4),
            }
          : const Color(0xFFFFFFFF),
      primary = CaptionText._read(
        block.primaryText,
        language: block.primaryLanguage,
        alias: block.primaryReadingText,
        eligible: block.primaryReadingEligible,
        readings: block.primaryReadings,
      ),
      secondary = CaptionText._read(
        block.secondaryText,
        language: block.secondaryLanguage,
        alias: block.secondaryReadingText,
        eligible: block.secondaryReadingEligible,
        readings: block.secondaryReadings,
      ),
      expiry = block.expiresAtMs ?? expiry;

  final String id;
  final String occupant;
  final int order;
  final bool peer;
  final bool active;
  final bool bilingual;
  final Color color;
  final CaptionText primary;
  final CaptionText secondary;
  final int? expiry;
}

typedef Placement = (String, double, double, double, double, double);

final class CaptionScene {
  const CaptionScene({
    this.revision = -1,
    this.calibration,
    this.blocks = const [],
    this.lower = false,
    this.divided = false,
  });

  factory CaptionScene.fromSnapshot(Map<String, Object?> message) {
    final payload = message['payload']! as Map<String, Object?>;
    final blocks = payload['blocks']! as List<Object?>;
    final expiries = message['caption_expires_at_ms'] as List<Object?>?;
    return CaptionScene(
      revision: payload['revision']! as int,
      calibration: _placement(
        Calibration.fromJson(payload['calibration']! as Map<String, Object?>),
      ),
      blocks: _ordered([
        for (final (index, block) in blocks.indexed)
          CaptionBlock(
            Block.fromJson(block! as Map<String, Object?>),
            expiry: expiries?.length == blocks.length
                ? expiries![index] as int?
                : null,
          ),
      ]),
      lower: payload['lower_slot'] == true,
      divided: payload['speaker_divider'] == true,
    );
  }

  factory CaptionScene.fromScene(ToRendererScene scene) => CaptionScene(
    revision: scene.number,
    calibration: _placement(scene.calibration),
    blocks: _ordered([for (final block in scene.blocks) CaptionBlock(block)]),
    lower: scene.lowerSlot ?? false,
    divided: scene.speakerDivider ?? false,
  );

  static Placement _placement(Calibration at) => (
    at.anchor,
    at.offsetX,
    at.offsetY,
    at.distance,
    at.textScale,
    at.backgroundAlpha,
  );

  static List<CaptionBlock> _ordered(List<CaptionBlock> blocks) =>
      blocks..sort((a, b) {
        final order = a.order.compareTo(b.order);
        return order != 0 ? order : a.occupant.compareTo(b.occupant);
      });

  final int revision;
  final Placement? calibration;
  final List<CaptionBlock> blocks;
  final bool lower;
  final bool divided;
}
