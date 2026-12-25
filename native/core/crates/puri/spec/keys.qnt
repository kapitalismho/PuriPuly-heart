module keys {
  type World = {
    answering: bool,
    key: str,
    late: int,
    watched: bool,
    change: str,
    waiting: int,
    verified: int,
  }

  var c: World

  var asked: bool
  var replied: bool
  var tried: bool

  pure val HOW = Set("right", "wrong", "replaced")

  pure def left(w: World): World = {
    ...w,
    key: if (w.key == "ready" or w.key == "checking") "staged" else "none",
    late: if (w.key == "checking") w.late + 1 else w.late,
  }

  pure def rest(w: World): World =
    if (w.answering or w.waiting == 0) w
    else { ...w.left(), answering: true, waiting: w.waiting - 1 }

  action becomes(after: World, isTried: bool): bool = all {
    c' = after.rest(),
    asked' = asked,
    replied' = replied,
    tried' = isTried,
  }

  action init = all {
    c' = {
      answering: false, key: "none", late: 0, watched: false,
      change: "none", waiting: 0, verified: 0,
    },
    asked' = false,
    replied' = true,
    tried' = false,
  }

  action userSends = all {
    c' = { ...c.left(), answering: true, key: "none", waiting: 0 },
    asked' = true,
    replied' = replied,
    tried' = tried,
  }

  action userCancels = all {
    c' = {
      ...c.left(),
      answering: false,
      key: "none",
      watched: false,
      change: if (c.change == "saving") "forgotten" else if (c.change == "card") "none" else c.change,
      waiting: 0,
    },
    asked' = asked,
    replied' = replied,
    tried' = false,
  }

  action modelOffersBoth = all {
    c.answering, asked, c.change == "none",
    c' = { ...c, key: "staged", change: "card" },
    asked' = false,
    replied' = replied,
    tried' = tried,
  }

  action ends(shows: bool): bool = {
    val key = if (shows and c.key == "staged") "ready" else c.key
    all {
      c.answering,
      c' = { ...c, answering: false, key: key }.rest(),
      asked' = false,
      replied' = shows,
      tried' = tried,
    }
  }

  action modelAnswers = ends(true)

  action modelFails = ends(false)

  action userEntersTheKey = all {
    c.key == "ready",
    becomes({ ...c, key: "checking", watched: true }, true),
  }

  action userDismissesTheKey = all {
    c.key == "ready" or c.key == "checking",
    becomes({ ...c.left(), key: "none", watched: false }, false),
  }

  pure def rightKey(w: World): World = {
    ...w, key: "none", watched: false, waiting: w.waiting + 1, verified: w.verified + 1,
  }

  action checkEnds = {
    nondet how = HOW.oneOf()
    all {
      c.key == "checking",
      becomes(if (how == "right") c.rightKey() else { ...c, key: "ready" }, how != "right"),
    }
  }

  action lateCheckEnds = {
    nondet how = HOW.oneOf()
    all {
      c.late > 0,
      becomes({ ...c, late: c.late - 1 }, tried),
    }
  }

  action settingsKeyIsChecked = {
    nondet works = Set(true, false).oneOf()
    val late = if (c.key == "checking") c.late + 1 else c.late
    val key = if (c.key == "checking") "ready" else c.key
    all {
      if (not(c.watched)) becomes(c, tried)
      else if (works) becomes({ ...c.rightKey(), late: late }, false)
      else becomes({ ...c, key: key, late: late }, tried),
    }
  }

  action userConfirms = all {
    c.change == "card",
    becomes({ ...c, change: "saving" }, tried),
  }

  action saveEnds = all {
    c.change == "saving" or c.change == "forgotten",
    becomes({
      ...c,
      change: "none",
      waiting: if (c.change == "saving") c.waiting + 1 else c.waiting,
    }, tried),
  }

  action step = any {
    userSends,
    userCancels,
    modelOffersBoth,
    modelAnswers,
    modelFails,
    userEntersTheKey,
    userDismissesTheKey,
    checkEnds,
    lateCheckEnds,
    settingsKeyIsChecked,
    userConfirms,
    saveEnds,
  }

  val noCardIsLost = (not(c.answering) and replied) implies c.key != "staged"

  val aRightKeyIsAwaited = tried implies c.watched

  val nothingIsLeftLying = not(c.answering) implies c.waiting == 0

  val holds = and {
    noCardIsLost,
    aRightKeyIsAwaited,
    nothingIsLeftLying,
    c.key == "checking" implies c.watched,
  }

  val keyRightAfterItsTurn = c.verified > 0 and c.late > 0
}
