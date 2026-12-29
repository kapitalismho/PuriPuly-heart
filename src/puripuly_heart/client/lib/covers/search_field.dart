import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';

class SearchField extends StatelessWidget {
  const SearchField({
    super.key,
    required this.label,
    required this.controller,
    required this.onChanged,
  });

  final String label;
  final TextEditingController controller;
  final ValueChanged<String> onChanged;

  @override
  Widget build(BuildContext context) => LabelField(
    label: label,
    controller: controller,
    onChanged: onChanged,
    trailing: controller.text.isEmpty
        ? null
        : WordButton(
            label: context.app.text('search.clear'),
            onTap: () {
              controller.clear();
              onChanged('');
            },
            builder: (context, hover, down) =>
                const DrawnIcon(Drawn.cross, size: 30),
          ),
  );
}
