module desk {
  const EXPIRY: int
  const DECODE: int
  const LOOK: int
  const LOAD: int
  const FETCH: int
  const GRACE: int
  const KILLED: int
  const JOBS: int
  const PASSING_TIMES: Set[int]

  type Job = { who: str, left: int }

  type Core = {
    phase: str,
    left: int,
    cuda: bool,
    known: bool,
    avoided: bool,
    repairing: bool,
    seats: str -> str,
    holds: Set[str],
    releasing: bool,
    looks: bool,
    planned: bool,
    queue: List[Job],
    running: str,
    withdrawn: bool,
    cancelled: bool,
    told: Set[(str, str)],
  }

  pure val CHANNELS = Set("self", "peer", "trial")

  type Seen = { stage: str, wakes: int, seats: str -> str, pending: str -> int, told: Set[(str, str)] }

  var c: Core
  var seen: Seen
  var nvidia: bool

  var lives: bool
  var owed: str -> int
  var twoAtOnce: bool
  var startedForNobody: bool
  var disturbed: bool
  var droppedWhileOn: bool
  var releasedTooEarly: bool

  pure def tell(s: Core, what: str): Core = { ...s, told: s.told.union(Set((what, ""))) }
  pure def tellTo(s: Core, what: str, who: str): Core = { ...s, told: s.told.union(Set((what, who))) }
  pure def somebody(s: Core, seats: Set[str]): bool = CHANNELS.exists(who => seats.contains(s.seats.get(who)))
  pure def asks(s: Core): bool = s.somebody(Set("waiting", "seated"))
  pure def held(s: Core): bool = s.planned and s.holds.size() > 0
  pure def needs(s: Core): bool = s.asks() or s.held()
  pure def runs(s: Core): bool = s.running != ""
  pure def idle(s: Core): Core = { ...s, running: "", withdrawn: false, cancelled: false }

  pure def stop(s: Core): Core = { ...s.tell("close").idle(), phase: "stopping", left: GRACE }
  pure def kill(s: Core): Core = { ...s.tell("kill").idle(), phase: "dying", left: KILLED }

  pure def eachChannel(s: Core, change: (Core, str) => Core): Core =
    s.change("self").change("peer").change("trial")

  pure def sendAway(s: Core): Core = {
    val answers = s.eachChannel((t, who) =>
      if (t.seats.get(who) == "waiting") t.tellTo("refused", who)
      else if (t.seats.get(who) == "seated") t.tellTo("evicted", who)
      else t)
    { ...answers, seats: CHANNELS.mapBy(_ => "none"), queue: [] }
  }

  pure def giveUp(s: Core): Core = { ...s.sendAway(), avoided: false, repairing: false }

  pure def broke(s: Core): Core =
    if (not(s.asks())) s
    else if (s.repairing) s.giveUp()
    else { ...s, repairing: true, avoided: s.avoided or s.cuda }

  pure def answerFailed(s: Core): Core =
    if (s.withdrawn) s.idle() else s.tellTo("failed", s.running).idle()

  pure def failRunning(s: Core): Core = s.answerFailed().broke()

  pure def runOut(s: Core): Core =
    if (s.cuda or not(s.asks())) s.failRunning() else s.answerFailed().giveUp()

  pure def cannotStart(s: Core): Core =
    if (s.phase == "loading" and s.cuda) { ...s, avoided: true } else { ...s, looks: false }.giveUp()

  pure def load(s: Core): Core = { ...s.tell(if (s.cuda) "load cuda" else "load vulkan"), phase: "loading", left: LOAD }

  pure def look(s: Core): Core =
    { ...s.tell("spawn vulkan").tell("look"), phase: "looking", left: LOOK, cuda: false }

  pure def begin(before: Core, alive: bool, hasNvidia: bool): Core = {
    val s = { ...before, looks: false, planned: true }
    if (not(s.known)) s.look()
    else if (hasNvidia and not(s.avoided)) {
      if (alive) s.stop()
      else { ...s.tell("fetch"), phase: "fetching", left: FETCH, cuda: true }
    }
    else if (alive) { ...s, cuda: false }.load()
    else { ...s.tell("spawn vulkan"), cuda: false }.load()
  }

  pure def seat(s: Core): Core =
    s.eachChannel((t, who) =>
      if (t.seats.get(who) == "waiting") { ...t.tellTo("opened", who), seats: t.seats.set(who, "seated") } else t)

  pure def answerRelease(s: Core, what: str): Core =
    if (s.releasing) { ...s.tell(what), releasing: false } else s

  pure def takeNext(s: Core): Core =
    if (s.runs() or s.queue.length() == 0) s
    else {
      ...s.tellTo("decode", s.queue.head().who),
      running: s.queue.head().who, left: DECODE, queue: s.queue.tail(),
    }

  pure def settle(before: Core, hasNvidia: bool): Core = {
    val after = before.takeUp(hasNvidia)
    { ...after, repairing: after.repairing and after.needs() }
  }

  pure def takeUp(rest: Core, hasNvidia: bool): Core =
    if (rest.phase == "stuck") rest.sendAway().answerRelease("kept")
    else if (rest.phase == "empty") {
      if (rest.asks()) rest.begin(false, hasNvidia)
      else if (rest.looks) { ...rest, planned: false }.look()
      else { ...rest, planned: false }
    }
    else if (rest.phase == "fetching" and not(rest.needs())) { ...rest.tell("drop fetch"), phase: "empty", left: -1, planned: false }
    else if (rest.phase == "loading" and not(rest.needs())) rest.stop()
    else if (rest.phase == "looking" and not(rest.needs()) and not(rest.looks)) rest.stop()
    else if (rest.phase == "ready") {
      if (rest.needs()) rest.seat().takeNext() else if (rest.runs()) rest.kill() else rest.stop()
    }
    else rest

  pure def expire(s: Core): Core = {
    val late = CHANNELS.filter(who => s.queue.select(job => job.left <= 0 and job.who == who).length() > 0)
    val answers = s.eachChannel((t, who) => if (late.contains(who)) t.tellTo("expired", who) else t)
    { ...answers, queue: s.queue.select(job => job.left > 0) }
  }

  pure def alarm(s: Core): Core =
    if (s.left != 0) s
    else if (s.phase == "looking" or s.phase == "loading") s.cannotStart().kill()
    else if (s.phase == "fetching") { ...s.tell("drop fetch"), avoided: true, phase: "empty", left: -1 }
    else if (s.phase == "ready") s.failRunning().kill()
    else if (s.phase == "stopping") s.kill()
    else { ...s, phase: "stuck", left: -1 }

  pure def pass(s: Core, time: int): Core = {
    ...s,
    left: if (s.left < 0) s.left else s.left - time,
    queue: s.queue.foldl([], (jobs, job) => jobs.append({ ...job, left: job.left - time })),
  }

  pure def nextAlarm(s: Core): int = {
    val phase = if (s.left < 0) FETCH else s.left
    s.queue.foldl(phase, (least, job) => if (job.left < least) job.left else least)
  }

  pure def pendingOf(s: Core, who: str): int =
    s.queue.select(job => job.who == who).length()
      + (if (s.running == who and not(s.withdrawn)) 1 else 0)

  pure def show(s: Core): Seen = {
    stage: if (Set("dying", "stuck").contains(s.phase)) "stopping" else s.phase,
    wakes: if (s.left < 0 and s.queue.length() == 0) -1 else s.nextAlarm(),
    seats: s.seats,
    pending: CHANNELS.mapBy(who => s.pendingOf(who)),
    told: s.told,
  }

  pure def says(s: Core, what: str): bool = s.told.contains((what, ""))
  pure def spawns(s: Core): bool = s.says("spawn vulkan") or s.says("spawn cuda")

  action happens(after: Core, gone: bool, handStop: str, calm: bool): bool = {
    val shown = after.settle(nvidia)
    val alive = lives and not(gone)
    all {
      c' = shown,
      seen' = shown.show(),
      nvidia' = nvidia,
      lives' = (alive or shown.spawns()),
      owed' = CHANNELS.mapBy(who => shown.pendingOf(who)),
      twoAtOnce' = (twoAtOnce or alive and shown.spawns()),
      startedForNobody' = (startedForNobody or (shown.spawns() or shown.says("fetch")) and not(shown.needs() or shown.looks)),
      disturbed' = (disturbed or handStop != "" and
        CHANNELS.exists(who => who != handStop and shown.pendingOf(who) != owed.get(who))),
      droppedWhileOn' = (droppedWhileOn or calm and shown.holds.size() > 0
        and Set("close", "kill", "drop fetch").exists(what => shown.says(what))),
      releasedTooEarly' = (releasedTooEarly or shown.says("released") and alive and c.planned and c.phase != "looking"),
    }
  }

  pure def quiet(s: Core): Core = { ...s, told: Set() }

  action init = all {
    nondet has = Set(true, false).oneOf()
    nvidia' = has,
    c' = {
      phase: "empty", left: -1, cuda: false, known: false, avoided: false, repairing: false,
      seats: CHANNELS.mapBy(_ => "none"), holds: Set(), releasing: false, looks: false, planned: false, queue: [], running: "",
      withdrawn: false, cancelled: false, told: Set(),
    },
    seen' = {
      stage: "empty", wakes: -1, seats: CHANNELS.mapBy(_ => "none"), pending: CHANNELS.mapBy(_ => 0), told: Set(),
    },
    lives' = false,
    owed' = CHANNELS.mapBy(_ => 0),
    twoAtOnce' = false,
    startedForNobody' = false,
    disturbed' = false,
    droppedWhileOn' = false,
    releasedTooEarly' = false,
  }

  action sessionOpens = {
    nondet who = CHANNELS.oneOf()
    all {
      c.seats.get(who) == "none",
      happens(
        { ...c.quiet(), seats: c.seats.set(who, "waiting"), holds: c.holds.union(Set(who)) },
        false, "", true),
    }
  }

  action sentenceEnds = {
    nondet who = CHANNELS.oneOf()
    all {
      Set("waiting", "seated").contains(c.seats.get(who)),
      c.pendingOf(who) < JOBS,
      happens({ ...c.quiet(), queue: c.queue.append({ who: who, left: EXPIRY }) }, false, "", true),
    }
  }

  action sessionCloses = {
    nondet who = CHANNELS.oneOf()
    all {
      Set("waiting", "seated").contains(c.seats.get(who)),
      val left = { ...c.quiet(), seats: c.seats.set(who, "none"), queue: c.queue.select(job => job.who != who) }
      val stopped =
        if (c.running != who or c.withdrawn) left
        else { ...left.tellTo("cancel", who), withdrawn: true, cancelled: true }
      happens(stopped, false, who, true),
    }
  }

  action channelGoesOff = {
    nondet who = CHANNELS.oneOf()
    all {
      c.holds.contains(who),
      c.seats.get(who) == "none",
      happens({ ...c.quiet(), holds: c.holds.exclude(Set(who)) }, false, who, true),
    }
  }

  action userDeletes = {
    val used = c.asks()
      or c.held() and not(Set("empty", "stopping", "dying", "stuck").contains(c.phase))
    happens(
      if (used) c.quiet().tell("kept")
      else if (not(c.planned) or c.phase == "looking") c.quiet().tell("released")
      else { ...c.quiet(), releasing: true },
      false, "", true)
  }

  action appLooks = happens(
    { ...c.quiet(), looks: c.looks or not(c.known) or c.phase == "empty" }, false, "", true)

  action workerFinds = all {
    c.phase == "looking",
    val found = { ...c.quiet(), known: true, looks: false }
    happens(if (c.needs()) found.begin(true, nvidia) else found.stop(), false, "", false),
  }

  action filesCome = {
    nondet whole = Set(true, false).oneOf()
    all {
      c.phase == "fetching",
      happens(
        if (whole) c.quiet().tell("spawn cuda").load()
        else { ...c.quiet(), avoided: true, phase: "empty", left: -1 },
        false, "", true),
    }
  }

  action workerLoads = all {
    c.phase == "loading",
    happens({ ...c.quiet(), phase: "ready", left: -1 }, false, "", true),
  }

  action workerRefuses = all {
    Set("looking", "loading").contains(c.phase),
    happens(c.quiet().cannotStart().stop(), false, "", false),
  }

  action workerAnswers = all {
    c.phase == "ready",
    c.runs(),
    val heard = if (c.withdrawn) c.quiet() else c.quiet().tellTo("heard", c.running)
    happens({ ...heard.idle(), left: -1, repairing: false }, false, "", true),
  }

  action workerCancels = all {
    c.cancelled,
    happens({ ...c.quiet().idle(), left: -1 }, false, "", true),
  }

  action outputIncomplete = all {
    c.phase == "ready",
    c.runs(),
    happens({ ...c.quiet().answerFailed(), left: -1 }, false, "", true),
  }

  action workerFails = all {
    c.phase == "ready",
    c.runs(),
    happens(c.quiet().failRunning().stop(), false, "", false),
  }

  action workerRunsOut = all {
    c.phase == "ready",
    c.runs(),
    happens(c.quiet().runOut().stop(), false, "", false),
  }

  action workerExits = all {
    lives,
    val after =
      if (c.phase == "ready") (if (c.runs()) c.quiet().failRunning() else c.quiet().broke())
      else if (Set("looking", "loading").contains(c.phase)) c.quiet().cannotStart()
      else c.quiet()
    happens({ ...after, phase: "empty", left: -1 }.answerRelease("released"), true, "", false),
  }

  action timePasses = {
    nondet seconds = PASSING_TIMES.oneOf()
    val time = if (seconds < c.nextAlarm()) seconds else c.nextAlarm()
    happens(c.quiet().pass(time).expire().alarm(), false, "", c.phase == "ready" and not(c.runs()))
  }

  action step = any {
    sessionOpens, sentenceEnds, sessionCloses, channelGoesOff, userDeletes, appLooks, workerFinds, filesCome, workerLoads,
    workerRefuses, workerAnswers, workerCancels, outputIncomplete, workerFails, workerRunsOut, workerExits, timePasses,
  }

  action busyStep = any {
    sessionOpens, sentenceEnds, sessionCloses, channelGoesOff, userDeletes, appLooks, workerFinds, workerLoads, workerAnswers,
    workerCancels, outputIncomplete, workerFails, workerRunsOut,
    all { Set("stopping", "dying").contains(c.phase), workerExits },
  }

  val oneWorker = not(twoAtOnce)
  val startedForSomebody = not(startedForNobody)
  val othersKeepTheirWork = not(disturbed)
  val aModelStaysWhileOn = not(droppedWhileOn)
  val releasedWithoutWorker = not(releasedTooEarly)
  val releasesEnd = c.releasing implies Set("stopping", "dying").contains(c.phase)
  val nobodyKeepsNoWorker = not(c.needs()) implies
    or { Set("empty", "stopping", "dying", "stuck").contains(c.phase), c.phase == "looking" and c.looks }
  val emptyIsEmpty = c.phase == "empty" implies and { not(lives), not(c.asks()) }
  val oneDecode = c.runs() implies c.phase == "ready"
  val everythingEnds = c.phase != "empty" and c.phase != "stuck" implies or { c.left > 0, c.phase == "ready" and not(c.runs()) }
  val waitingWorkIsTaken = c.phase == "ready" and not(c.runs()) implies c.queue.length() == 0
  val leaversHaveNoWork = CHANNELS.forall(who =>
    c.seats.get(who) == "none" implies c.pendingOf(who) == 0)

  val safe = and {
    oneWorker, startedForSomebody, othersKeepTheirWork, nobodyKeepsNoWorker, emptyIsEmpty, oneDecode,
    everythingEnds, waitingWorkIsTaken, leaversHaveNoWork, aModelStaysWhileOn, releasedWithoutWorker, releasesEnd,
  }

  val bothTalk = c.phase == "ready" and Set("self", "peer").forall(who => c.pendingOf(who) > 0)
  val cancelsOne = c.cancelled and c.queue.length() > 0
  val runsOnCuda = c.phase == "ready" and c.cuda
  val repairs = c.phase == "loading" and c.repairing
  val fellBack = c.phase == "ready" and nvidia and not(c.cuda)
  val getsStuck = c.phase == "stuck"
  val keptInAGap = c.phase == "ready" and not(c.asks()) and not(c.runs())
  val trialEndsInAGap = c.phase == "ready" and c.holds == Set("self") and c.seats.get("self") == "none"
  val askedWhileLooking = c.phase == "looking" and c.looks and c.asks()
  val deletedWhileAnotherStarts = c.releasing and c.asks()
}

module real {
  import desk(
    EXPIRY = 12, DECODE = 30, LOOK = 60, LOAD = 300, FETCH = 1800, GRACE = 2, KILLED = 5, JOBS = 2,
    PASSING_TIMES = Set(1, 5, 12, 30, 1800)
  ).*
}
