import 'dart:convert';
import 'dart:io';

void main(List<String> arguments) {
  final journal = File('${arguments[arguments.indexOf('--config') + 1]}.core');
  void note(String text) =>
      journal.writeAsStringSync('$text\n', mode: FileMode.append);
  void say(Object message) => stdout.writeln(jsonEncode(message));

  final calibration = {
    'anchors': <Object>[],
    'text_scales': <Object>[],
    'distance': {'minimum': 0, 'maximum': 1},
    'offset_step': .1,
  };

  note('started');
  stdout.writeln('a library greets the console');
  say({'state': 'ready', 'protocol': 2, 'instance_id': 'fake'});
  stdin
      .transform(utf8.decoder)
      .transform(const LineSplitter())
      .listen(
        (line) {
          final message = jsonDecode(line) as Map<String, Object?>;
          note(message['name'] as String? ?? message['type']! as String);
          switch (message) {
            case {'type': 'hello'}:
              say({
                'type': 'welcome',
                'protocol': 2,
                'core_version': '0',
                'instance_id': 'fake',
                'session': 'one',
              });
              say({
                'type': 'state',
                'version': 1,
                'previous': null,
                'sections': {
                  'choices': {
                    'checked': false,
                    'fields': {
                      'locale': {'applies': true, 'max_items': 1},
                      'osc.mode': {'applies': true, 'max_items': 1},
                    },
                    'calibration': calibration,
                    'gpu_discovered': false,
                    'recent_languages': ['ko'],
                  },
                },
                'collections': <String, Object>{},
              });
            case {'type': 'command', 'name': 'crash'}:
              exit(3);
            case {'type': 'command', 'name': 'narrow', 'id': final String id}:
              say({
                'type': 'state',
                'version': 2,
                'previous': 1,
                'sections': <String, Object>{},
                'collections': <String, Object>{},
                'parts': {
                  'choices': {
                    'checked': true,
                    'fields': {
                      'locale': {'applies': false},
                    },
                  },
                },
              });
              say({
                'type': 'finished',
                'id': id,
                'operation': {
                  'id': id,
                  'command': 'narrow',
                  'status': 'applied',
                  'progress_percent': null,
                  'code': null,
                  'message': null,
                  'field': null,
                  'needs': null,
                  'diagnostic_id': null,
                },
                'result': null,
              });
          }
        },
        onDone: () {
          note('ended');
          exit(0);
        },
      );
}
