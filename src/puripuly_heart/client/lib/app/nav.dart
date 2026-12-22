import 'package:flutter/widgets.dart';

import '../ui/press.dart';

enum Place {
  dash,
  chat,
  hub,
  translation,
  photo,
  overlay,
  general,
  audio,
  presets,
  voice,
  link,
  about;

  bool get inSettings => switch (this) {
    dash || chat || hub || about => false,
    _ => true,
  };

  int get tab => switch (this) {
    dash => 0,
    chat => 1,
    about => 3,
    _ => 2,
  };

  int get pages => switch (this) {
    translation || general => 2,
    _ => 1,
  };
}

enum CoverTone { plain, warn, hot }

abstract class CoverPage {
  const CoverPage();

  String get name;
  bool get once => false;
  bool get strip => true;
  bool get bare => false;
  bool get required => false;
  bool get keepsPlainStart => false;
  CoverTone get tone => CoverTone.plain;
  Widget build(BuildContext context);
}

final class OpenCover {
  OpenCover(this.page, this.origin);

  final CoverPage page;
  final PressOrigin? origin;
  final key = GlobalKey();
  final shake = ValueNotifier(0);
  bool washed = false;
}

enum Aside { history, key }

final class Spot {
  const Spot(this.place, this.aside, this.covers);

  final Place place;
  final Aside? aside;
  final List<CoverPage> covers;

  @override
  bool operator ==(Object other) =>
      other is Spot &&
      other.place == place &&
      other.aside == aside &&
      other.covers.length == covers.length &&
      _inside(covers, other.covers);

  @override
  int get hashCode => Object.hash(
    place,
    aside,
    Object.hashAll(covers.map((item) => item.name)),
  );
}

bool _inside(List<CoverPage> part, List<CoverPage> whole) {
  if (part.length > whole.length) {
    return false;
  }
  for (final (index, cover) in part.indexed) {
    if (cover.name != whole[index].name) {
      return false;
    }
  }
  return true;
}

enum Arrival { enter, up, down, still }

final class Nav extends ChangeNotifier {
  Place place = Place.dash;
  Arrival arrival = Arrival.enter;
  int visit = 0;
  String? fold;
  int page = 0;
  Aside? aside;
  final covers = <OpenCover>[];
  final leaving = <OpenCover>[];
  final _past = <Spot>[];
  final _next = <Spot>[];
  Spot _now = const Spot(Place.dash, null, []);
  bool _travelling = false;

  OpenCover? get top => covers.lastOrNull;

  List<CoverPage> get _kept => [
    for (final cover in covers)
      if (!cover.page.once) cover.page,
  ];

  Spot get _here => Spot(place, aside, _kept);

  void _track() {
    final here = _here;
    if (_travelling) {
      return;
    }
    if (here == _now) {
      _now = here;
      return;
    }
    if (_past.isNotEmpty && _past.last == here) {
      _past.removeLast();
      _next.add(_now);
    } else {
      _past.add(_now);
      _next.clear();
    }
    _now = here;
  }

  void _changed() {
    _track();
    notifyListeners();
  }

  void go(Place to, {Arrival arrival = Arrival.enter}) {
    for (final cover in covers) {
      leaving.remove(cover);
    }
    covers.clear();
    this.arrival = arrival;
    visit++;
    place = to;
    fold = null;
    page = 0;
    aside = null;
    _changed();
  }

  void setFold(String? value) {
    if (fold != value) {
      fold = value;
      notifyListeners();
    }
  }

  void toggleFold(String value) => setFold(fold == value ? null : value);

  void setAside(Aside? value) {
    if (aside != value) {
      aside = value;
      _changed();
    }
  }

  bool turn(int step) {
    final to = page + step;
    if (to < 0 || to >= place.pages) {
      return false;
    }
    page = to;
    fold = null;
    notifyListeners();
    return true;
  }

  void open(CoverPage cover) {
    covers.add(OpenCover(cover, PressOrigin.current));
    _changed();
  }

  void close({CoverPage? page, bool wash = false}) {
    final index = page == null
        ? covers.length - 1
        : covers.lastIndexWhere((cover) => identical(cover.page, page));
    if (index < 0) {
      return;
    }
    final cover = covers.removeAt(index)..washed = wash;
    leaving.add(cover);
    _changed();
  }

  void left(OpenCover cover) {
    if (leaving.remove(cover)) {
      notifyListeners();
    }
  }

  bool _travel(List<Spot> from, List<Spot> to) {
    if (from.isEmpty) {
      return false;
    }
    final target = from.removeLast();
    to.add(_here);
    _travelling = true;
    if (target.place == place && _inside(target.covers, _kept)) {
      while (_kept.length > target.covers.length) {
        close();
      }
    } else {
      if (target.place != place || !_inside(_kept, target.covers)) {
        go(target.place);
      }
      target.covers.skip(_kept.length).toList().forEach(open);
    }
    aside = target.aside;
    _travelling = false;
    _now = _here;
    notifyListeners();
    return true;
  }

  void back() {
    final cover = top;
    if (cover != null && cover.page.required) {
      cover.shake.value++;
      return;
    }
    if (cover != null && cover.page.once) {
      close();
      return;
    }
    if (fold != null && place != Place.overlay) {
      setFold(null);
      return;
    }
    if (!_travel(_past, _next)) {
      up();
    }
  }

  void forward() {
    if (top?.page.once ?? false) {
      return;
    }
    _travel(_next, _past);
  }

  void up() {
    final cover = top;
    if (cover != null) {
      cover.page.required ? cover.shake.value++ : close();
    } else if (fold != null && place != Place.overlay) {
      setFold(null);
    } else if (aside != null) {
      setAside(null);
    } else if (place.inSettings) {
      go(Place.hub);
    }
  }
}
