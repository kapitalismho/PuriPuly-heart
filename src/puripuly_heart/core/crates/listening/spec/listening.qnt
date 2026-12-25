module listening {
  const EARLY: bool
  const LOADING: int
  const OPENING: int
  const ENDING: int
  const PASSING_TIMES: Set[int]

  type Core = {
    wanted: bool,
    failed: bool,
    plan: int,
    refused: int,
    asked: str,
    here: str,
    repaired: bool,
    line: int,
    ready: bool,
    proven: bool,
    lineLeft: int,
    earlier: int,
    leaving: bool,
    outage: bool,
    opening: int,
    openingLeft: int,
    held: int,
    ear: int,
    earFor: str,
    earLeft: int,
    orders: List[str],
    phase: str,
    waits: Set[str],
  }

  pure val PLANS = Set(0, 1, 2, 3, 4, 5)
  pure val NONE = -1

  pure def service(plan: int): str =
    if (plan == 0 or plan == 3) "cloud"
    else if (plan == 1 or plan == 4) "local"
    else if (plan == 2) "voice"
    else if (plan == 5) "keyless"
    else "none"
  pure def place(plan: int): int = if (plan == 3 or plan == 4) 2 else 1
  pure def recognizes(plan: int): bool = service(plan) != "voice"
  pure def manner(plan: int): str = if (EARLY or service(plan) == "voice") service(plan) else "own"

  var c: Core
  var wish: bool
  var startedAfterStop: bool
  var twoEars: bool

  pure def order(s: Core, what: str): Core = { ...s, orders: s.orders.append(what) }
  pure def trying(s: Core): bool = s.wanted and not(s.failed)
  pure def hearing(s: Core): bool = s.ear != 0 and s.earLeft == NONE
  pure def alike(s: Core): bool = s.line != NONE and service(s.line) == service(s.plan)

  pure def giveUp(s: Core, admission: bool): Core =
    { ...s.order("report"), failed: true, wanted: s.wanted and EARLY and not(admission) }

  pure def decline(s: Core, admission: bool): Core =
    if (s.line == NONE) s.giveUp(admission) else { ...s.order("report"), refused: s.plan }

  pure def release(s: Core, how: str): Core =
    { ...s.order(how), line: NONE, ready: false, proven: false, lineLeft: NONE, leaving: false, earlier: NONE, outage: false }

  pure def serve(s: Core, plan: int): Core = {
    val ready = service(plan) != "local"
    {
      ...s.order("serve"), line: plan, ready: ready, proven: ready, outage: false,
      lineLeft: if (ready) NONE else LOADING, earlier: if (ready) NONE else s.earlier,
    }
  }

  pure def stopEar(s: Core): Core = if (s.hearing()) { ...s.order("stop ear"), earLeft: ENDING } else s

  pure def leaveSound(s: Core): Core =
    if (s.opening != 0 or s.held != 0) { ...s.order("leave sound"), opening: 0, openingLeft: NONE, held: 0 } else s

  pure def leaveModels(s: Core): Core = {
    val left = if (s.asked != "") s.order("leave models") else s
    { ...left, asked: "", here: "" }
  }

  pure def open(s: Core): Core =
    if (s.opening == place(s.plan)) s
    else { ...s.leaveSound().order("open"), opening: place(s.plan), openingLeft: OPENING }

  pure def provide(s: Core): Core =
    if (s.alike()) s
    else if (service(s.plan) == "keyless") s.decline(false)
    else if (service(s.plan) == "local" and s.here != "local")
      if (s.asked == "local") s else { ...s.leaveModels().order("obtain"), asked: "local" }
    else if (s.line != NONE and recognizes(s.line) and recognizes(s.plan))
      { ...s, earlier: if (s.proven) s.line else s.earlier }.serve(s.plan)
    else {
      val quiet = s.stopEar()
      if (quiet.ear != 0) quiet
      else if (quiet.line != NONE) quiet.release("release when finished").serve(s.plan)
      else quiet.serve(s.plan)
    }

  pure def hear(s: Core): Core = {
    val way = manner(if (s.alike()) s.plan else s.line)
    if (s.line == NONE) s.stopEar().leaveSound()
    else if (s.ear != 0 and not(s.hearing())) s
    else if (s.hearing() and s.ear != place(s.plan))
      if (s.held == place(s.plan)) s.stopEar() else s.open()
    else if (s.hearing())
      (if (s.earFor != way) { ...s.order("change"), earFor: way } else s).leaveSound()
    else if (not(EARLY) and not(s.ready) and s.earlier == NONE) s.leaveSound()
    else if (s.held == place(s.plan)) { ...s.order("listen"), held: 0, ear: s.held, earFor: way }
    else s.open()
  }

  pure def letGo(s: Core): Core = if (s.leaving and s.ear == 0) s.release("release when finished") else s

  pure def windDown(s: Core): Core = {
    val quiet = { ...s.leaveModels().leaveSound(), refused: NONE }.stopEar()
    if (not(s.failed))
      if (quiet.line != NONE or quiet.leaving) quiet.release("release now") else quiet
    else if (quiet.line != NONE)
      { ...quiet, line: NONE, ready: false, proven: false, lineLeft: NONE, leaving: true }.letGo()
    else quiet
  }

  pure def settle(s: Core): Core = {
    val free = s.letGo()
    val tried =
      if (not(free.trying())) free
      else {
        val provided = if (free.line == NONE or free.refused != free.plan) free.provide() else free
        if (provided.trying()) provided.hear() else provided
      }
    if (tried.trying()) tried else tried.windDown()
  }

  pure def told(s: Core): str =
    if (not(s.trying())) if (s.ear != 0) "stopping" else if (s.failed) "failed" else "off"
    else if (s.line == NONE) "model"
    else if (not(s.ready) and s.earlier == NONE) "recognition"
    else if (s.hearing()) "on"
    else "sound"

  pure def givenUp(s: Core, damaged: bool): Core =
    if (s.earlier != NONE) { ...{ ...(if (s.alike()) s.decline(false) else s), earlier: NONE }.serve(s.earlier), proven: true }
    else if (damaged and service(s.line) == "local" and not(s.repaired))
      { ...s, repaired: true, here: "", asked: "" }.release("release now")
    else {
      val told = s.giveUp(false)
      if (not(EARLY) and s.phase == "on") told.order("alert") else told
    }

  pure def STARTS: Set[str] = Set("obtain", "serve", "open", "listen", "change")
  pure def orders(s: Core, what: Set[str]): bool = s.orders.indices().exists(i => what.contains(s.orders[i]))

  pure def answered(s: Core): Core = {
    val settled = Set("on", "off", "failed").contains(s.phase)
    val takenUp = not(s.wanted) or s.earlier == NONE and (settled or s.phase == "model")
    { ...s, waits: s.waits.filter(who => if (who == "plan") not(takenUp) else not(settled)) }
  }

  pure def switchWaits(s: Core, on: bool): Core =
    { ...s, waits: if (on) s.waits.exclude(Set("off")).union(Set("on")) else Set("off") }

  action happens(after: Core, asks: bool): bool = {
    val settled = after.settle()
    all {
      c' = { ...settled, phase: settled.told() }.answered(),
      wish' = asks,
      startedAfterStop' = (startedAfterStop or not(asks) and settled.orders(STARTS)),
      twoEars' = (twoEars or after.ear != 0 and settled.orders(Set("listen"))),
    }
  }

  pure def quiet(s: Core): Core = { ...s, orders: [] }

  action init = all {
    c' = {
      wanted: false, failed: false, plan: 0, refused: NONE, asked: "", here: "", repaired: false,
      line: NONE, ready: false, proven: false, lineLeft: NONE, earlier: NONE, leaving: false, outage: false,
      opening: 0, openingLeft: NONE, held: 0, ear: 0, earFor: "", earLeft: NONE, orders: [], phase: "off",
      waits: Set(),
    },
    wish' = false,
    startedAfterStop' = false,
    twoEars' = false,
  }

  action userSwitches = {
    nondet on = Set(true, false).oneOf()
    val fresh = not(on) or not(c.trying())
    happens({
      ...c.quiet().switchWaits(on), wanted: on,
      failed: if (fresh) false else c.failed, repaired: if (fresh) false else c.repaired,
    }, on)
  }

  action userRetries = all {
    c.failed, c.wanted,
    happens({ ...c.quiet(), failed: false, waits: c.waits.union(Set("on")) }, wish),
  }

  action settingsChange = {
    nondet plan = PLANS.oneOf()
    happens(
      if (plan == c.plan) c.quiet()
      else {
        ...c.quiet(), waits: c.waits.union(Set("plan")), plan: plan, refused: NONE, repaired: false,
        failed: c.failed and not(c.wanted) and not(EARLY) and service(plan) == "keyless",
      },
      wish)
  }

  action modelArrives = {
    nondet good = Set(true, false).oneOf()
    all {
      c.asked != "",
      happens({
        val s = { ...c.quiet(), asked: "", here: if (good) c.asked else "" }
        if (good or service(s.plan) != "local") s else s.decline(true)
      }, wish),
    }
  }

  action soundOpens = {
    nondet good = Set(true, false).oneOf()
    all {
      c.opening != 0,
      happens({
        val s = { ...c.quiet(), opening: 0, openingLeft: NONE, held: if (good) c.opening else 0 }
        if (good) s else s.giveUp(false)
      }, wish),
    }
  }

  action serviceIsReady = all {
    c.line != NONE,
    happens({ ...c.quiet(), ready: true, proven: true, lineLeft: NONE, earlier: NONE, outage: false }, wish),
  }

  action serviceHasTrouble = all {
    c.line != NONE,
    happens({ ...c.quiet(), outage: true }, wish),
  }

  action serviceGivesUp = {
    nondet damaged = Set(true, false).oneOf()
    all { c.line != NONE, happens(c.quiet().givenUp(damaged), wish) }
  }

  action earEnds = all {
    c.ear != 0,
    happens({
      val s = { ...c.quiet(), ear: 0, earFor: "", earLeft: NONE }
      if (c.hearing()) s.giveUp(false) else s
    }, wish),
  }

  pure def spend(left: int, time: int): int = if (left == NONE) NONE else if (left > time) left - time else 0

  pure def pass(s: Core, time: int): Core = {
    val spent = {
      ...s, lineLeft: spend(s.lineLeft, time), openingLeft: spend(s.openingLeft, time), earLeft: spend(s.earLeft, time),
    }
    val loaded = if (spent.lineLeft == 0) spent.givenUp(false) else spent
    val opened = if (loaded.openingLeft == 0) loaded.giveUp(false) else loaded
    if (opened.earLeft == 0) { ...opened, ear: 0, earFor: "", earLeft: NONE }.order("leave ear").order("report")
    else opened
  }

  pure def nextWake(s: Core): int =
    Set(s.lineLeft, s.openingLeft, s.earLeft).filter(left => left != NONE).fold(PASSING_TIMES.fold(0, (a, b) => if (a > b) a else b), (a, b) => if (a < b) a else b)

  action timePasses = {
    nondet time = PASSING_TIMES.oneOf()
    all { time <= c.nextWake(), happens(c.quiet().pass(time), wish) }
  }

  action waited = happens(c.quiet().pass(c.nextWake()), wish)

  action step = any {
    userSwitches, userRetries, settingsChange, modelArrives, soundOpens,
    serviceIsReady, serviceHasTrouble, serviceGivesUp, earEnds, timePasses, waited,
  }

  action switchedOn = happens({ ...c.quiet().switchWaits(true), wanted: true, failed: if (c.trying()) c.failed else false, repaired: if (c.trying()) c.repaired else false }, true)
  action goodModel = all { c.asked != "", happens({ ...c.quiet(), asked: "", here: c.asked }, wish) }
  action goodSound = all { c.opening != 0, happens({ ...c.quiet(), opening: 0, openingLeft: NONE, held: c.opening }, wish) }
  action luckyStep = any { switchedOn, settingsChange, goodModel, goodSound, serviceIsReady, serviceGivesUp, earStops }
  action earStops = all { c.ear != 0, not(c.hearing()), happens({ ...c.quiet(), ear: 0, earFor: "", earLeft: NONE }, wish) }

  val laterStopWins = not(startedAfterStop) and (c.wanted implies wish)
  val offIsSilent = not(wish) implies and {
    not(c.hearing()), c.opening == 0, c.held == 0, c.asked == "", c.line == NONE,
  }
  val oneEar = not(twoEars)
  val startingEnds = Set("model", "recognition", "sound", "stopping").contains(c.phase) implies or {
    c.asked != "", c.lineLeft > 0, c.openingLeft > 0, c.earLeft > 0,
  }
  val nothingIsLost = c.phase == "on" implies and {
    c.alike() or c.asked != "" or c.refused == c.plan,
    c.ear == place(c.plan) or c.opening == place(c.plan),
    c.ear == place(c.plan) implies c.earFor == manner(if (c.alike()) c.plan else c.line),
  }
  val restIsRest = Set("off", "failed").contains(c.phase) implies and {
    c.ear == 0, c.line == NONE, c.opening == 0, c.held == 0, not(c.leaving),
  }

  val nobodyWaitsInVain = and {
    not(wish) implies c.waits.subseteq(Set("off")),
    wish implies not(c.waits.contains("off")),
    not(c.wanted) and c.ear == 0 implies c.waits == Set(),
    Set("on", "off", "failed").contains(c.phase) and c.earlier == NONE implies c.waits == Set(),
  }

  val safe = and { laterStopWins, offIsSilent, oneEar, startingEnds, nothingIsLost, restIsRest, nobodyWaitsInVain }

  val keepsTheEarlier = c.phase == "on" and c.refused != NONE
  val movesTheEar = c.phase == "on" and c.opening != 0
  val hearsBeforeReady = c.hearing() and not(c.ready)
  val waitsForAChange = c.phase == "on" and c.waits == Set("plan")
  val repairsTheModel = c.repaired and c.phase == "on"
}

module listen {
  import listening(EARLY = true, LOADING = 2100000, OPENING = 45000, ENDING = 5000, PASSING_TIMES = Set(1000, 4000, 40000)).*
}

module talk {
  import listening(EARLY = false, LOADING = 2100000, OPENING = 45000, ENDING = 5000, PASSING_TIMES = Set(1000, 4000, 40000)).*
}
