module controls {
  const PATIENCE: int
  const TIMES: Set[int]
  const NAMES: Set[str]
  const CHOICES: Set[int]

  type Value = { name: str, value: int }
  type Command = { ticket: int, name: str, value: int }

  type App = {
    ours: str -> int,
    wire: str -> int,
    on: bool,
    told: bool,
    broken: bool,
    waiting: Set[str],
    patienceLeft: int,
    running: Set[Command],
    queue: List[Value],
    newest: str -> int,
    failed: str -> int,
    given: int,
    asked: Set[Command],
    sent: Set[Value],
  }

  pure val UNKNOWN = -1
  pure def values(name: str): Set[int] = if (name == "talk" or name == "mute") Set(0, 1) else CHOICES

  var c: App

  var sinceAvatar: int
  var matched: Set[str]
  var wanted: int
  var lastAsked: int
  var what: str

  pure def isOpen(s: App, name: str): bool =
    s.running.exists(r => r.name == name) or s.queue.indices().exists(i => s.queue[i].name == name)

  pure def opposed(s: App, v: Value): bool =
    s.running.exists(r => r.name == v.name and r.value != v.value)
      or s.queue.indices().exists(i => s.queue[i].name == v.name and s.queue[i].value != v.value)

  pure def publish(s: App): App = {
    val names = NAMES.filter(n => s.on and s.told and not(s.broken) and not(s.isOpen(n)) and s.wire.get(n) != s.ours.get(n))
    {
      ...s,
      sent: s.sent.union(names.map(n => { name: n, value: s.ours.get(n) })),
      wire: s.wire.keys().mapBy(n => if (names.contains(n)) s.ours.get(n) else s.wire.get(n)),
    }
  }

  pure def forget(s: App): App = { ...s, wire: NAMES.mapBy(_ => UNKNOWN) }

  pure def begin(s: App, v: Value): App = {
    val command = { ticket: s.given + 1, name: v.name, value: v.value }
    {
      ...s,
      given: s.given + 1,
      running: s.running.union(Set(command)),
      asked: s.asked.union(Set(command)),
      newest: s.newest.set(v.name, s.given + 1),
    }
  }

  pure def runNext(s: App): App =
    if (s.running.exists(r => r.name != "talk")) s
    else {
      val queue = if (s.queue.length() > 0 and s.queue[0] == { name: "preset", value: 0 }) s.queue.tail() else s.queue
      if (queue.length() == 0) { ...s, queue: queue } else { ...s, queue: queue.tail() }.begin(queue[0])
    }

  pure def accept(s: App, v: Value): App = {
    val heard = { ...s, wire: s.wire.set(v.name, v.value), failed: s.failed.set(v.name, UNKNOWN) }
    if (v.name == "talk") heard.begin(v)
    else {
      val others = if (v.name == "mute") heard.queue else heard.queue.select(q => q.name != v.name)
      { ...heard, queue: others.append(v) }.runNext()
    }
  }

  pure def isEcho(s: App, v: Value): bool = and {
    s.wire.get(v.name) == v.value, s.ours.get(v.name) == v.value,
    s.failed.get(v.name) != v.value, not(s.opposed(v)),
  }

  pure def newAvatar(s: App): App = {
    ...s.forget(), told: false, waiting: NAMES, patienceLeft: PATIENCE,
    newest: NAMES.mapBy(_ => UNKNOWN), failed: NAMES.mapBy(_ => UNKNOWN),
  }

  pure def quiet(s: App): App = { ...s, asked: Set(), sent: Set() }

  pure def askedLanguage(s: App, before: int): int = {
    val languages = s.asked.filter(r => r.name == "language")
    if (languages == Set()) before else languages.map(r => r.value).fold(before, (_, v) => v)
  }

  action becomes(later: App, name: str): bool = all {
    c' = later, what' = name,
    sinceAvatar' = sinceAvatar, matched' = matched, wanted' = wanted,
    lastAsked' = askedLanguage(later, lastAsked),
  }

  action init = all {
    c' = {
      ours: NAMES.mapBy(_ => 0), wire: NAMES.mapBy(_ => 0), on: true, told: true, broken: false,
      waiting: Set(), patienceLeft: 0, running: Set(), queue: [],
      newest: NAMES.mapBy(_ => UNKNOWN), failed: NAMES.mapBy(_ => UNKNOWN), given: 0, asked: Set(), sent: Set(),
    },
    sinceAvatar' = PATIENCE, matched' = Set(), wanted' = UNKNOWN, lastAsked' = UNKNOWN, what' = "init",
  }

  action vrchatSends = {
    nondet name = NAMES.oneOf()
    nondet value = values(name).oneOf()
    val v = { name: name, value: value }
    val s = c.quiet()
    val ignored = s.waiting.contains(name)
    val matches = s.wire.get(name) == value and s.ours.get(name) == value
    val later =
      if (not(s.on)) s
      else if (ignored) { ...s, waiting: if (matches) s.waiting.exclude(Set(name)) else s.waiting }
      else if (s.isEcho(v)) s
      else s.accept(v)
    val heard = later.publish()
    all {
      c' = heard, what' = "vrchat",
      sinceAvatar' = sinceAvatar,
      matched' = if (s.on and s.wire.get(name) == value and s.ours.get(name) == value) matched.union(Set(name)) else matched,
      wanted' = if (name == "language" and s.on and not(ignored) and not(s.isEcho(v))) value else wanted,
      lastAsked' = askedLanguage(heard, lastAsked),
    }
  }

  action vrchatSendsNonsense = becomes(if (c.on) c.quiet().forget().publish() else c.quiet(), "nonsense")

  action avatarChanges = all {
    c' = if (c.on) c.quiet().newAvatar() else c.quiet(), what' = "avatar",
    sinceAvatar' = 0, matched' = Set(), wanted' = wanted, lastAsked' = lastAsked,
  }

  action avatarIsReady = all {
    c.on, not(c.told),
    becomes({ ...c.quiet().forget(), told: true }.publish(), "ready"),
  }

  action windowSets = {
    nondet name = NAMES.oneOf()
    nondet value = values(name).oneOf()
    val s = c.quiet()
    becomes({ ...s, ours: s.ours.set(name, value) }.publish(), "window")
  }

  action commandSettles = {
    nondet command = c.running.oneOf()
    nondet how = Set("applied", "applied", "half", "refused").oneOf()
    val s = c.quiet()
    val chosen = if (how == "refused") s.ours else s.ours.set(command.name, command.value)
    val ours = if (command.name == "preset" and how != "refused") chosen.set("language", command.value) else chosen
    val shown = { ...s, ours: ours }.publish()
    val settled = {
      ...shown,
      running: shown.running.exclude(Set(command)),
      failed: if (how != "applied" and shown.newest.get(command.name) == command.ticket and command.name == "talk")
        shown.failed.set(command.name, command.value) else shown.failed,
    }
    becomes(settled.runNext().publish(), "settled")
  }

  action networkChanges = {
    nondet broken = Set(true, false).oneOf()
    becomes({ ...c.quiet(), broken: broken }.publish(), "network")
  }

  action userSwitches = {
    val s = c.quiet()
    val later = if (s.on) { ...s, on: false, told: false, queue: [] } else { ...s, on: true }.newAvatar()
    all {
      c' = later, what' = "switch", matched' = Set(),
      sinceAvatar' = 0,
      wanted' = lastAsked, lastAsked' = lastAsked,
    }
  }

  action timePasses = {
    nondet milliseconds = TIMES.oneOf()
    val left = if (c.patienceLeft > milliseconds) c.patienceLeft - milliseconds else 0
    all {
      c' = { ...c.quiet(), patienceLeft: left, waiting: if (left == 0) Set() else c.waiting },
      what' = "time",
      sinceAvatar' = if (sinceAvatar + milliseconds > PATIENCE) PATIENCE else sinceAvatar + milliseconds,
      matched' = matched, wanted' = wanted, lastAsked' = lastAsked,
    }
  }

  action step = any {
    vrchatSends, vrchatSends, vrchatSends, vrchatSends,
    commandSettles, commandSettles, commandSettles,
    windowSets, avatarIsReady, avatarIsReady, timePasses,
    avatarChanges, vrchatSendsNonsense, networkChanges, userSwitches,
  }

  action rests = becomes(c.quiet(), "rest")

  action boundedStep = any {
    all { c.given < 3, step },
    all { c.given >= 3, any { commandSettles, avatarIsReady, timePasses, rests } },
  }

  action calmStep = any { vrchatSends, vrchatSends, commandSettles, windowSets, avatarChanges, avatarIsReady, avatarIsReady, timePasses }

  val runningIsNotPublished = c.sent.forall(v => not(c.isOpen(v.name)))
  val avatarDefaultsAreIgnored = what == "vrchat" implies
    c.asked.forall(r => sinceAvatar >= PATIENCE or matched.contains(r.name))
  val restIsPublished = (c.on and c.told and not(c.broken)) implies
    NAMES.forall(n => c.isOpen(n) or c.wire.get(n) == c.ours.get(n))
  val oneAtATime = c.running.filter(r => r.name != "talk").size() <= 1
  val quickChangesAreReduced = Set("language", "preset").forall(n =>
    c.queue.indices().filter(i => c.queue[i].name == n).size() <= 1)
  val lastChoiceWins = not(c.isOpen("language")) implies lastAsked == wanted
  val nobodyWaitsForNothing = (c.queue.length() > 0) implies c.running.exists(r => r.name != "talk")
  val silentWhenOff = not(c.on) implies c.sent == Set()
  val everyCommandIsNew = c.asked.forall(r => r.ticket <= c.given and c.asked.filter(o => o.ticket == r.ticket).size() == 1)

  invariant safe = and {
    runningIsNotPublished, avatarDefaultsAreIgnored, restIsPublished, oneAtATime, quickChangesAreReduced,
    lastChoiceWins, nobodyWaitsForNothing, silentWhenOff, everyCommandIsNew,
  }

  observation defaultWasIgnored = what == "vrchat" and c.asked == Set() and c.waiting == NAMES and c.told
  observation matchEndsTheWait = c.waiting != Set() and c.waiting != NAMES
  observation talkWasOvertaken = c.running.filter(r => r.name == "talk").size() > 1
  observation someoneQueues = c.queue.length() > 1
  observation failedTalkIsTriedAgain = what == "vrchat" and c.asked.exists(r => r.name == "talk" and c.ours.get("talk") == r.value)
  observation correction = what == "settled" and c.sent != Set() and c.asked == Set()
  observation queueSurvivesAvatar = not(c.told) and c.on and c.queue.length() > 0
}

module real {
  import controls(
    PATIENCE = 1500, TIMES = Set(100, 700, 1499, 1500), NAMES = Set("talk", "mute", "language", "preset"),
    CHOICES = Set(0, 1, 2)
  ).*
}

module bounded {
  import controls(
    PATIENCE = 2, TIMES = Set(1), NAMES = Set("talk", "language", "preset"), CHOICES = Set(0, 1)
  ).*
}
