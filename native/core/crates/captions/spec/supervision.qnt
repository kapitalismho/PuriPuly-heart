module supervision {
  const STARTUP: int
  const ANSWER: int
  const FAREWELL: int
  const MINUTE: int
  const PAUSE: int
  const PASSING_TIMES: Set[int]

  type Core = {
    wanted: bool,
    target: str,
    compatibility: bool,
    phase: str,
    afterLeaving: str,
    patienceLeft: int,
    healthyFor: int,
    current: bool,
    asked: bool,
    restarts: int,
    fallback: bool,
    reopened: bool,
    cause: str,
    causeToReport: str,
    lives: str,
    livesCompatibly: bool,
    saidReady: bool,
    killed: bool,
    orders: List[str],
    lifecycle: str,
  }

  pure val RESTARTS = 3

  var c: Core

  var twoLivedAtOnce: bool
  var startedUnwanted: bool

  pure def order(s: Core, what: str): Core = { ...s, orders: s.orders.append(what) }

  pure def start(s: Core): Core = {
    val where = if (s.fallback) "desktop" else s.target
    {
      ...s.order(if (where == "steamvr") "start steamvr" else "start desktop"),
      phase: "starting", patienceLeft: STARTUP, healthyFor: -1, current: false, asked: false,
      lives: where, livesCompatibly: where == "steamvr" and s.compatibility, saidReady: false, killed: false,
    }
  }

  pure def goOn(s: Core): Core = {
    val gone = { ...s, lives: "none", killed: false, saidReady: false, patienceLeft: -1, healthyFor: -1, asked: false, current: false }
    if (not(s.wanted)) { ...gone, phase: "off", afterLeaving: "start" }
    else if (s.afterLeaving == "start") gone.start()
    else if (s.afterLeaving == "pause") { ...gone, phase: "paused", patienceLeft: PAUSE * s.restarts }
    else { ...gone, phase: "failed", cause: s.causeToReport, reopened: false }
  }

  pure def askToLeave(s: Core, afterLeaving: str): Core =
    { ...s.order("close"), phase: "leaving", afterLeaving: afterLeaving, patienceLeft: FAREWELL }

  pure def kill(s: Core, afterLeaving: str): Core =
    { ...s.order("kill"), phase: "leaving", afterLeaving: afterLeaving, patienceLeft: -1, killed: true }

  pure def trouble(s: Core, why: str, how: str): Core = {
    val steamvrMissing = s.lives == "steamvr" and why == "steamvr_not_running"
    val after =
      if (s.healthyFor >= 0) {
        val used = if (s.healthyFor >= MINUTE) 0 else s.restarts
        if (used < RESTARTS) { ...s, restarts: used + 1, afterLeaving: "pause" } else { ...s, restarts: used, afterLeaving: "fail" }
      }
      else if (s.lives == "desktop" and why == "window_reveal_lost" and not(s.reopened))
        { ...s, reopened: true, afterLeaving: "start" }
      else if (steamvrMissing) { ...s, fallback: true, afterLeaving: "start" }
      else { ...s, afterLeaving: "fail" }
    val named = { ...after, causeToReport: why }
    if (how == "gone") named.goOn()
    else if (how == "kill" or steamvrMissing and s.healthyFor < 0) named.kill(after.afterLeaving)
    else named.askToLeave(after.afterLeaving)
  }

  pure def alarm(s: Core): Core =
    if (s.phase == "starting") s.trouble("startup_timeout", "kill")
    else if (s.phase == "connected") s.trouble("native_acceptance_timeout", "kill")
    else if (s.phase == "leaving") s.kill(s.afterLeaving)
    else s.start()

  pure def show(s: Core): Core =
    if (Set("starting", "connected").contains(s.phase) and not(s.asked) and not(s.current))
      { ...s.order("scene"), current: true, asked: true, patienceLeft: if (s.phase == "connected") ANSWER else s.patienceLeft }
    else s

  pure def spend(s: Core, time: int): Core = {
    ...s,
    patienceLeft: if (s.patienceLeft < 0) -1 else s.patienceLeft - time,
    healthyFor: if (s.healthyFor < 0) -1 else if (s.healthyFor + time > MINUTE) MINUTE else s.healthyFor + time,
  }

  pure def advance(s: Core, time: int): Core = {
    val rung = range(0, 5).foldl({ core: s, left: time }, (r, _) =>
      if (r.core.patienceLeft >= 0 and r.core.patienceLeft <= r.left)
        { core: r.core.spend(r.core.patienceLeft).alarm().show(), left: r.left - r.core.patienceLeft }
      else r)
    rung.core.spend(rung.left)
  }

  pure def told(s: Core): str =
    if (s.phase == "off" or s.phase == "failed" or s.phase == "connected") s.phase
    else if (s.phase == "leaving" and (not(s.wanted) or s.afterLeaving == "fail")) "stopping"
    else if (s.reopened) "recovering"
    else "starting"

  pure def count(orders: List[str], what: Set[str]): int = orders.indices().filter(i => what.contains(orders[i])).size()

  pure def STARTS: Set[str] = Set("start steamvr", "start desktop")

  action happens(after: Core, what: str): bool = {
    val shown = show(after)
    all {
      c' = { ...shown, lifecycle: shown.told() },
      twoLivedAtOnce' = (twoLivedAtOnce or shown.orders.count(STARTS) > 0 and c.lives != "none" and what != "gone"),
      startedUnwanted' = (startedUnwanted or shown.orders.count(STARTS) > 0 and not(shown.wanted)),
    }
  }

  pure def quiet(s: Core): Core = { ...s, orders: [] }

  action init = all {
    nondet target = Set("steamvr", "desktop").oneOf()
    c' = {
      wanted: false, target: target, compatibility: false, phase: "off", afterLeaving: "start",
      patienceLeft: -1, healthyFor: -1, current: false, asked: false, restarts: 0, fallback: false, reopened: false,
      cause: "", causeToReport: "", lives: "none", livesCompatibly: false, saidReady: false, killed: false, orders: [], lifecycle: "off",
    },
    twoLivedAtOnce' = false,
    startedUnwanted' = false,
  }

  pure def switchedOff(s: Core): Core = {
    val off = { ...s, wanted: false, fallback: false, reopened: false }
    if (Set("starting", "connected").contains(s.phase)) off.askToLeave("start")
    else if (s.phase == "leaving") off
    else { ...off, phase: "off", patienceLeft: -1 }
  }

  pure def switchedOn(s: Core): Core = {
    val fresh = not(s.wanted) or s.phase == "failed" or (s.phase == "leaving" and s.afterLeaving == "fail")
    if (not(fresh)) s
    else {
      val clean = { ...s, wanted: true, fallback: false, reopened: false, restarts: 0, afterLeaving: "start" }
      if (s.phase == "leaving") clean else clean.start()
    }
  }

  action userSwitches = {
    nondet on = Set(true, false).oneOf()
    happens(if (on) c.quiet().switchedOn() else c.quiet().switchedOff(), if (on) "on" else "off by hand")
  }

  action userMovesCaptions = {
    nondet target = Set("steamvr", "desktop").oneOf()
    val s = c.quiet()
    val chosen = { ...s, target: target, fallback: if (target == s.target) s.fallback else false }
    happens(
      if (target != s.target and s.wanted and s.phase != "failed") chosen.switchedOff() else chosen,
      "moved")
  }

  action userSetsCompatibility = {
    nondet on = Set(true, false).oneOf()
    val s = { ...c.quiet(), compatibility: on }
    val runs = Set("starting", "connected").contains(s.phase) and s.lives == "steamvr"
    happens(if (runs and c.compatibility != on) s.askToLeave("start") else s, "compatibility")
  }

  action pictureChanges = happens({ ...c.quiet(), current: false }, "picture")

  action noticeComes = {
    val s = c.quiet()
    happens(if (s.phase == "connected" and s.lives == "steamvr") s.order("notice") else s, "notice")
  }

  action programIsMissing = {
    nondet why = Set("missing_executable", "steamvr_not_running").oneOf()
    all {
      c.lives != "none", not(c.saidReady), not(c.killed),
      why == "steamvr_not_running" implies c.lives == "steamvr",
      happens(if (c.phase == "leaving") c.quiet().goOn() else c.quiet().trouble(why, "gone"), "gone"),
    }
  }

  pure def isHeard(s: Core): bool = s.lives != "none" and not(s.killed)

  action rendererIsReady = all {
    c.isHeard(), not(c.saidReady),
    happens({
      val s = { ...c.quiet(), saidReady: true }
      if (s.phase == "starting") { ...s, phase: "connected", patienceLeft: if (s.asked) ANSWER else -1, healthyFor: 0, cause: "", reopened: false } else s
    }, "ready"),
  }

  action rendererAnswers = all {
    c.isHeard(), c.saidReady,
    happens(if (c.phase == "connected") { ...c.quiet(), asked: false, patienceLeft: -1 } else c.quiet(), "answer"),
  }

  action rendererFails = {
    nondet why = Set("render_failed", "steamvr_not_running", "window_reveal_lost").oneOf()
    all {
      c.isHeard(),
      why == "steamvr_not_running" implies c.lives == "steamvr",
      why == "window_reveal_lost" implies c.lives == "desktop",
      happens(if (c.phase == "leaving") c.quiet() else c.quiet().trouble(why, "ask"), "trouble"),
    }
  }

  action steamvrCloses = all {
    c.isHeard(), c.lives == "steamvr",
    happens(
      if (c.phase == "leaving") c.quiet() else c.quiet().switchedOff(),
      "steamvr closed"),
  }

  action rendererExits = {
    nondet code = Set(0, 1, 10, 20, 21).oneOf()
    all {
      c.lives != "none",
      happens(
        if (c.phase == "leaving") c.quiet().goOn()
        else if (c.phase == "connected") c.quiet().trouble("runtime_crashed", "gone")
        else c.quiet().trouble(
          if (code == 10) "contract_mismatch"
          else if (code == 20) "openvr_init_failed"
          else if (code == 21) "renderer_init_failed"
          else "unknown", "gone"),
        "gone"),
    }
  }

  action timePasses = {
    nondet milliseconds = PASSING_TIMES.oneOf()
    happens(c.quiet().advance(milliseconds), "time")
  }

  action step = any {
    userSwitches, userMovesCaptions, userSetsCompatibility, pictureChanges, noticeComes, programIsMissing,
    rendererIsReady, rendererAnswers, rendererFails, steamvrCloses, rendererExits, timePasses,
  }

  action brokenStep = any { userSwitchesOn, rendererIsReady, rendererAnswers, rendererFails, rendererExits, timePasses }
  action userSwitchesOn = happens(c.quiet().switchedOn(), "on")

  val oneRenderer = not(twoLivedAtOnce)
  val startedOnlyWhenWanted = not(startedUnwanted)
  val offIsOff = and {
    Set("off", "failed", "paused").contains(c.phase) iff c.lives == "none",
    not(c.wanted) implies Set("off", "leaving").contains(c.phase),
    c.phase == "off" implies not(c.wanted),
  }
  val silenceEnds = c.lives != "none" implies or {
    c.killed,
    c.patienceLeft > 0,
    c.phase == "connected" and not(c.asked),
  }
  val newestPicture = (c.phase == "connected" and not(c.asked)) implies c.current
  val restartsAreLimited = c.restarts <= RESTARTS
  val savedChoiceStays = c.fallback implies c.target == "steamvr"
  val failureHasCause = c.phase == "failed" implies c.cause != ""
  val noticeStaysPrivate = c.orders.count(Set("notice")) > 0 implies and {
    c.orders.count(Set("notice")) == 1, c.phase == "connected", c.lives == "steamvr",
  }

  val safe = and {
    oneRenderer, startedOnlyWhenWanted, offIsOff, silenceEnds, newestPicture, restartsAreLimited,
    savedChoiceStays, failureHasCause, noticeStaysPrivate,
  }

  val fellBack = c.fallback and c.phase == "connected"
  val gaveUpAfterRestarts = c.phase == "failed" and c.restarts == RESTARTS
  val leavesUnwanted = not(c.wanted) and c.phase == "leaving"
  val reopenedWindow = c.reopened and c.phase == "starting"
  val noticeShown = c.orders.count(Set("notice")) == 1
  val killedSilent = c.killed and c.phase == "leaving" and c.afterLeaving == "pause"
  val switchedOnWhileLeaving = c.wanted and c.phase == "leaving" and c.afterLeaving == "start"
}

module real {
  import supervision(
    STARTUP = 15000, ANSWER = 2000, FAREWELL = 3000, MINUTE = 60000, PAUSE = 50,
    PASSING_TIMES = Set(50, 100, 1000, 2000, 3000, 15000, 60000)
  ).*
}

module small {
  import supervision(STARTUP = 3, ANSWER = 2, FAREWELL = 2, MINUTE = 4, PAUSE = 1, PASSING_TIMES = Set(1, 2, 4)).*
}
