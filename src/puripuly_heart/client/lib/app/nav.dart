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

typedef Where = (Place place, int page);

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
  OpenCover(this.page, this.origin, this.layer);

  final CoverPage page;
  final PressOrigin? origin;
  final int layer;
  final key = GlobalKey();
  final shake = ValueNotifier(0);
  final pull = ValueNotifier(0.0);
  bool Function()? onEscape;
  bool Function(int step)? onTurn;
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
  final _pages = <Place, int>{};
  Aside? _aside;
  final covers = <OpenCover>[];
  final leaving = <OpenCover>[];
  final _past = <Spot>[];
  final _next = <Spot>[];
  Spot _now = const Spot(Place.dash, null, []);
  final _origins = Expando<PressOrigin>();
  bool _travelling = false;
  int _layer = 0;

  int get page => _pages[place] ?? 0;
  Aside? get aside => place == Place.chat ? _aside : null;
  Where get view => (place, page);
  OpenCover? get top => covers.lastOrNull;

  List<CoverPage> get _kept => [
    for (final cover in covers)
      if (!cover.page.once) cover.page,
  ];

  Spot get _here => Spot(place, aside, _kept);

  void _track({required bool closing}) {
    final here = _here;
    if (_travelling) {
      return;
    }
    if (here == _now) {
      _now = here;
      return;
    }
    if (closing && _past.isNotEmpty && _past.last == here) {
      _past.removeLast();
      _next.add(_now);
    } else {
      _past.add(_now);
      if (_past.length > 60) {
        _past.removeAt(0);
      }
      _next.clear();
    }
    _now = here;
  }

  void _changed({bool closing = false}) {
    _track(closing: closing);
    notifyListeners();
  }

  void go(Place to, {Arrival arrival = Arrival.enter, bool bare = false}) {
    for (final cover in covers) {
      leaving.remove(cover);
    }
    covers.clear();
    this.arrival = arrival;
    visit++;
    place = to;
    fold = null;
    if (bare) {
      _aside = null;
    }
    _changed();
  }

  void setFold(String? value) {
    if (fold != value) {
      fold = value;
      notifyListeners();
    }
  }

  void setAside(Aside? value) {
    if (_aside != value) {
      _aside = value;
      _changed(closing: value == null);
    }
  }

  bool turn(int step) {
    final to = page + step;
    if (to < 0 || to >= place.pages) {
      return false;
    }
    _pages[place] = to;
    fold = null;
    notifyListeners();
    return true;
  }

  void open(CoverPage page, {PressOrigin? origin}) {
    final from = origin ?? PressOrigin.current;
    if (from != null && !_travelling) {
      _origins[page] = from;
    }
    covers.add(OpenCover(page, _origins[page], _layer++));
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
    _changed(closing: true);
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
    if (place == Place.chat) {
      _aside = target.aside;
    }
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
    if (cover == null && fold != null && place != Place.overlay) {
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
    if (cover?.onEscape?.call() ?? false) {
      return;
    }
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
