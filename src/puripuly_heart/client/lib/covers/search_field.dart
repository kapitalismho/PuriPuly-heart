import 'package:flutter/widgets.dart';

import '../app/model.dart';
import '../ui/icons.dart';
import '../ui/kit.dart';

class SearchField extends StatelessWidget {
  const SearchField({
    super.key,
    required this.controller,
    required this.hint,
    required this.onChanged,
  });

  final TextEditingController controller;
  final String hint;
  final VoidCallback onChanged;

  @override
  Widget build(BuildContext context) => Well(
    height: 58,
    padding: const EdgeInsets.fromLTRB(22, 4, 14, 0),
    child: Row(
      children: [
        Expanded(
          child: Entry(
            controller: controller,
            size: 24,
            hintSize: 22,
            hint: hint,
            onChanged: (_) => onChanged(),
          ),
        ),
        if (controller.text.isNotEmpty)
          WordButton(
            label: context.app.text('model_assets.action.cancel'),
            onTap: () {
              controller.clear();
              onChanged();
            },
            builder: (context, hover, down) =>
                const DrawnIcon(Drawn.cross, size: 24),
          ),
      ],
    ),
  );
}
