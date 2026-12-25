module replaced {
  type Settings = { recognizer: int, language: int }
  type Change = { before: Settings, after: Settings }
  type Told = { serving: Settings, refused: Settings }

  type Core = {
    settings: Settings,
    changes: List[Change],
    configures: bool,
    asked: List[Settings],
    told: List[Told],
    shown: Told,
    plan: Settings,
    line: Settings,
    ready: bool,
    proven: bool,
    earlier: Settings,
    refused: Settings,
    here: int,
    obtains: int,
    ended: bool,
  }

  var c: Core
  var expected: Settings
  var left: int

  pure val NONE = { recognizer: 0, language: 0 }
  pure val WORKS = 1
  pure val CANNOT_LOAD = 2
  pure val CANNOT_BE_HAD = 3
  pure val MOST = 5

  pure def chose(change: Change): bool = change.before.recognizer != change.after.recognizer

  pure def tell(s: Core): Core = {
    val now = {
      serving: if (s.earlier != NONE) s.earlier else if (s.ready) s.line else NONE,
      refused: s.refused,
    }
    val known = if (s.told.length() > 0) s.told[s.told.length() - 1] else s.shown
    if (now == known) s else { ...s, told: s.told.append(now) }
  }

  pure def serve(s: Core, plan: Settings, proven: bool): Core =
    { ...s, line: plan, ready: false, proven: proven }

  pure def provide(s: Core): Core =
    if (s.line == s.plan or s.refused == s.plan) s
    else if (s.here != s.plan.recognizer)
      { ...s, here: 0, obtains: s.plan.recognizer }
    else { ...s, earlier: if (s.proven) s.line else s.earlier }.serve(s.plan, false)

  pure def planned(s: Core): Core = {
    val moved = s.settings != s.plan
    val later = { ...s, configures: false, plan: s.settings, refused: if (moved) NONE else s.refused }
    later.provide().tell()
  }

  pure def obtained(s: Core): Core = {
    val idle = { ...s, obtains: 0 }
    val later =
      if (s.obtains != CANNOT_BE_HAD) { ...idle, here: s.obtains }
      else if (s.plan.recognizer == s.obtains) { ...idle, refused: s.plan }
      else idle
    later.provide().tell()
  }

  pure def loaded(s: Core): Core = {
    val later =
      if (s.line.recognizer != CANNOT_LOAD) { ...s, ready: true, proven: true, earlier: NONE }
      else if (s.earlier == NONE) { ...s, ended: true }
      else {
        val failed = if (s.line == s.plan) { ...s, refused: s.plan } else s
        { ...failed, earlier: NONE }.serve(s.earlier, true)
      }
    later.provide().tell()
  }

  pure def saved(s: Core, later: Settings): Core =
    if (later == s.settings) s
    else { ...s, settings: later, configures: true, changes: s.changes.append({ before: s.settings, after: later }) }

  pure def putBackOne(settings: Settings, change: Change): Settings = {
    recognizer:
      if (change.chose() and settings.recognizer == change.after.recognizer) change.before.recognizer
      else settings.recognizer,
    language:
      if (change.before.language != change.after.language and settings.language == change.after.language)
        change.before.language
      else settings.language,
  }

  pure def putBack(s: Core): Core = {
    val refused = s.asked[0]
    val later = { ...s, asked: s.asked.tail() }
    val some = s.changes.indices().exists(i => s.changes[i].chose())
    val back = s.changes.foldr(s.settings, (change, settings) =>
      if (change.chose() == some) settings.putBackOne(change) else settings)
    if (refused != s.settings or back == s.settings) later
    else { ...later, settings: back, configures: true, changes: s.changes.select(change => change.chose() != some) }
  }

  pure def heard(s: Core): Core = {
    val now = s.told[0]
    val served = s.changes.indices().filter(i => s.changes[i].after == now.serving)
    val behind =
      if (now.serving == s.settings) s.changes.length()
      else served.fold(0, (most, i) => if (i + 1 > most) i + 1 else most)
    val changes = s.changes.slice(behind, s.changes.length())
    {
      ...s, told: s.told.tail(), shown: now, changes: changes,
      asked: if (now.refused != NONE and changes.length() > 0) s.asked.append(now.refused) else s.asked,
    }
  }

  action init = {
    val first = { recognizer: WORKS, language: 1 }
    all {
      c' = {
        settings: first, changes: [], configures: false, asked: [], told: [],
        shown: { serving: first, refused: NONE }, plan: first, line: first, ready: true, proven: true,
        earlier: NONE, refused: NONE, here: WORKS, obtains: 0, ended: false,
      },
      expected' = first,
      left' = MOST,
    }
  }

  action changeTo(settings: Settings, wish: Settings): bool = all {
    not(c.configures), left > 0,
    c' = c.saved(settings),
    expected' = if (wish.recognizer == WORKS) wish else expected,
    left' = left - 1,
  }
  action chooseRecognizer = {
    nondet recognizer = Set(WORKS, CANNOT_LOAD, CANNOT_BE_HAD).oneOf()
    changeTo({ ...c.settings, recognizer: recognizer }, { ...expected, recognizer: recognizer })
  }
  action chooseLanguage = {
    nondet language = Set(1, 2).oneOf()
    changeTo({ ...c.settings, language: language }, { ...expected, language: language })
  }

  action goesOn(later: Core): bool = all { c' = later, expected' = expected, left' = left }
  action configure = all { c.configures, goesOn(c.planned()) }
  action obtain = all { c.obtains != 0, goesOn(c.obtained()) }
  action load = all { not(c.ready), goesOn(c.loaded()) }
  action notice = all { c.told.length() > 0, goesOn(c.heard()) }
  action takeBack = all { not(c.configures), c.asked.length() > 0, goesOn(c.putBack()) }

  action step = any { chooseRecognizer, chooseLanguage, configure, obtain, load, notice, takeBack }

  val rests = and {
    not(c.configures), c.obtains == 0, c.ready, c.told.length() == 0, c.asked.length() == 0,
  }
  val settingsAreWhatServes = rests implies and {
    c.settings == expected, c.line == c.settings, c.refused == NONE,
  }
  val nobodyIsCutOff = not(c.ended)
  val safe = settingsAreWhatServes and nobodyIsCutOff

  val twoFailed = rests and left < MOST - 1 and c.changes.length() == 0
  val languageOutlived = rests and c.settings.language == 2 and left < MOST - 1
}
