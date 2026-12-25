module changes {
  type World = {
    turn: str,
    byNotice: bool,
    sees: bool,
    decides: bool,
    card: bool,
    saving: int,
    minded: int,
    newest: bool,
    waiting: int,
    saved: int,
  }

  var c: World

  var calls: int
  var pressed: int
  var lost: int
  var read: int
  var ended: int
  var forgotten: int
  var hushed: int

  pure def rest(w: World): World =
    if (w.turn != "none" or w.waiting == 0) w
    else { ...w, turn: "preparing", byNotice: true, sees: false, decides: false, waiting: w.waiting - 1 }

  pure def over(w: World): World = {
    ...w, turn: "none", byNotice: false, sees: false, decides: false,
  }

  pure def answers(w: World): World = { ...w, turn: "answering", sees: false, decides: false }

  action becomes(after: World): bool = all {
    c' = after.rest(),
    read' = if (after.turn == "none" and after.waiting > 0) read + 1 else read,
    calls' = calls,
    pressed' = pressed,
    lost' = lost,
    ended' = ended,
    forgotten' = forgotten,
    hushed' = hushed,
  }

  action init = all {
    c' = {
      turn: "none", byNotice: false, sees: false, decides: false, card: false,
      saving: 0, minded: 0, newest: false, waiting: 0, saved: 0,
    },
    calls' = 0,
    pressed' = 0,
    lost' = 0,
    read' = 0,
    ended' = 0,
    forgotten' = 0,
    hushed' = 0,
  }

  action userSends = all {
    c' = { ...c.over(), turn: "preparing", waiting: 0 },
    read' = read + c.waiting,
    calls' = 0,
    pressed' = pressed,
    lost' = lost,
    ended' = ended,
    forgotten' = forgotten,
    hushed' = hushed,
  }

  action userCancels = all {
    c' = { ...c.over(), card: false, minded: 0, newest: false, waiting: 0 },
    read' = read + c.waiting,
    calls' = calls,
    pressed' = pressed,
    lost' = lost,
    ended' = ended,
    forgotten' = forgotten,
    hushed' = hushed,
  }

  action userResets = all {
    c' = { ...c.over(), card: false, minded: 0, newest: false, waiting: 0 },
    read' = read,
    calls' = calls,
    pressed' = pressed,
    lost' = lost,
    ended' = ended,
    forgotten' = forgotten + c.waiting,
    hushed' = hushed,
  }

  action userConfirms = all {
    c.card, c.saving < 3,
    c' = { ...c, card: false, saving: c.saving + 1, minded: c.minded + 1, newest: true },
    pressed' = pressed + 1,
    calls' = calls,
    lost' = lost,
    read' = read,
    ended' = ended,
    forgotten' = forgotten,
    hushed' = hushed,
  }

  action userPressesAnOldCard = all {
    pressed > 0,
    becomes(c),
  }

  action userDismisses = all {
    c.card,
    becomes({ ...c, card: false }),
  }

  action tokenIsThere = all {
    c.turn == "preparing",
    becomes({ ...c, turn: "deciding", sees: false, decides: c.byNotice }),
  }

  action tokenIsRefused = all {
    c.turn == "preparing",
    becomes(c.over()),
  }

  action appIsSeen = all {
    c.turn == "deciding", not(c.sees),
    becomes(if (c.decides) c.answers() else { ...c, sees: true }),
  }

  pure def decided(w: World): World = if (w.sees) w.answers() else { ...w, decides: true }

  action questionIsClassified = all {
    c.turn == "deciding", not(c.decides),
    becomes(c.decided()),
  }

  action fiveSecondsPass = all {
    c.turn == "deciding", not(c.decides),
    becomes(c.decided()),
  }

  action modelProposes = all {
    c.turn == "answering", calls < 3,
    c' = { ...c, turn: "proposing" },
    calls' = calls + 1,
    pressed' = pressed,
    lost' = lost,
    read' = read,
    ended' = ended,
    forgotten' = forgotten,
    hushed' = hushed,
  }

  action choicesCome = all {
    c.turn == "proposing",
    becomes({ ...c, turn: "answering", card: true, newest: false }),
  }

  action modelAnswers = all {
    c.turn == "answering",
    becomes(c.over()),
  }

  action modelFails = all {
    c.turn == "answering",
    becomes(c.over()),
  }

  action saveEnds = {
    nondet whose = Set("newest", "replaced", "forgotten").oneOf()
    nondet works = Set(true, false).oneOf()
    val after = {
      ...c,
      saving: c.saving - 1,
      minded: if (whose == "forgotten") c.minded else c.minded - 1,
      newest: c.newest and whose != "newest",
      waiting: if (whose == "newest") c.waiting + 1 else c.waiting,
      saved: if (works) c.saved + 1 else c.saved,
    }
    all {
      if (whose == "newest") c.newest
      else if (whose == "replaced") c.minded > (if (c.newest) 1 else 0)
      else c.saving > c.minded,
      c' = after.rest(),
      read' = if (after.turn == "none" and after.waiting > 0) read + 1 else read,
      ended' = if (whose == "forgotten") ended else ended + 1,
      lost' = if (works) lost else lost + 1,
      calls' = calls,
      pressed' = pressed,
      forgotten' = forgotten,
      hushed' = if (whose == "replaced") hushed + 1 else hushed,
    }
  }

  action step = any {
    userSends,
    userCancels,
    userResets,
    userConfirms,
    userPressesAnOldCard,
    userDismisses,
    tokenIsThere,
    tokenIsRefused,
    appIsSeen,
    questionIsClassified,
    fiveSecondsPass,
    modelProposes,
    choicesCome,
    modelAnswers,
    modelFails,
    saveEnds,
  }

  action changeStep = any {
    userSends,
    userCancels,
    userConfirms,
    tokenIsThere,
    appIsSeen,
    questionIsClassified,
    modelProposes,
    choicesCome,
    modelAnswers,
    saveEnds,
  }

  val onlyPressedChangesAreSaved = c.saved + c.saving + lost == pressed

  val puriHearsOfEveryEnd = ended == read + c.waiting + forgotten + hushed

  val nothingIsLeftLying = c.turn == "none" implies c.waiting == 0

  val holds = and {
    onlyPressedChangesAreSaved,
    puriHearsOfEveryEnd,
    nothingIsLeftLying,
    c.minded <= c.saving,
    c.newest implies c.minded > 0 and not(c.card),
  }

  val savesAfterAStop = c.saved > 0 and c.turn == "none" and ended == 0
}
