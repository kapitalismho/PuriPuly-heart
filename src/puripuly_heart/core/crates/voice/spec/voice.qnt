module voice {
  const START: int
  const STOP: int
  const HOLD: int
  const GRACE: int
  const RECOGNIZE: int
  const RUN: int
  const LISTENING: int
  const SOUNDS: Set[int]
  const TIMES: Set[int]

  // A timer holds the time that is left, or OFF. A command is numbered by the gesture that asks for it.
  pure val OFF = -1
  pure val SILENT = Set("outside", "superseded", "disabled", "hand_changed", "input_retired", "host_stopping")

  type Core = {
    wanted: str, closing: bool, reserved: bool,
    program: str, programLeft: int, launches: int,
    stage: str, current: int, holdLeft: int, heard: bool, ready: bool,
    away: bool, awayLeft: int, listened: int,
    command: int, sealed: bool, commandLeft: int, sound: int,
    authority: str, holder: int, runLeft: int,
    last: int, starts: Set[int], newest: int, phase: str, listenLeft: int, result: int,
    answered: int, failed: bool, written: bool,
    sounds: int, taps: int, shows: int, clears: int, recognitions: int, questions: int, runs: int, stops: int,
  }

  var c: Core
  var made: int
  var unopened: Set[int]
  var unheard: Set[int]
  var undecided: Set[int]
  var unfinished: Set[int]
  var began: int

  pure def isUp(s: Core): bool = Set("starting", "running").contains(s.program)
  pure def isListed(s: Core): bool = not(Set("failed", "disabled").contains(s.stage))
  pure def isHolding(s: Core): bool = Set("candidate", "admitted").contains(s.stage)
  pure def isUnconnected(s: Core): bool = Set("started", "waiting", "lost").contains(s.stage)

  // An id is older than another of the same session. Commands of different sessions have no order.
  pure def isBefore(s: Core, id: int, other: int): bool =
    id < other and not(s.starts.exists(start => id <= start and start < other))

  // What the wrist hears and feels. Words come with the second failure in a row and go with the next cue.
  pure def answer(s: Core, id: int, cue: str): Core =
    if (s.isBefore(id, s.answered)) s
    else if (cue == "") { ...s, answered: id }
    else {
      val words = cue == "check" and s.failed
      val reached = s.program == "running" and s.isListed() and s.stage != "starting"
      {
        ...s, answered: id, sounds: s.sounds + 1, failed: if (cue == "ready") s.failed else cue == "check",
        written: words,
        taps: if (reached) s.taps + 1 else s.taps,
        shows: if (reached and words) s.shows + 1 else s.shows,
        clears: if (reached and not(words) and s.written) s.clears + 1 else s.clears,
      }
    }

  // What the window shows of the last command that said something. An older one stays silent for good.
  pure def show(s: Core, id: int, explains: bool): Core =
    if (s.isBefore(id, s.newest)) s
    else {
      ...s, newest: id, phase: "idle", listenLeft: OFF,
      result: if (explains and s.stage != "disabled") id else s.result,
    }

  pure def tell(s: Core, id: int, cue: str): Core = s.show(id, cue != "").answer(id, cue)

  // While the program tells what the hand does, only the hand gives the microphone back.
  pure def giveBack(s: Core): Core = { ...s, away: false, awayLeft: OFF }
  pure def onItsOwn(s: Core): Core =
    if (s.away and s.awayLeft == OFF) { ...s, awayLeft: HOLD + GRACE } else s

  pure def end(s: Core, reason: str): Core =
    if (s.command == 0) s
    else {
      val here = s.current == s.command
      val free = {
        ...s, command: 0, sealed: false, commandLeft: OFF, sound: 0,
        authority: if (s.authority == "speaking") "none" else s.authority,
        heard: if (here) false else s.heard, ready: if (here) false else s.ready,
      }
      if (reason == "brush") free.show(s.command, false)
      else free.tell(s.command, if (SILENT.contains(reason)) "" else "check")
    }

  // A lost command that already runs is stopped, and it says how it ended once it has.
  pure def revoke(s: Core, reason: str): Core = {
    val free = { ...s, authority: "none", runLeft: OFF }
    if (s.authority == "deciding") free.tell(s.holder, if (reason == "input_lost") "check" else "")
    else if (s.authority != "running") free
    else if (reason == "input_lost") { ...s, runLeft: OFF, stops: s.stops + 1 }
    else { ...free, stops: s.stops + 1 }.tell(s.holder, "")
  }

  pure def lose(s: Core, reason: str): Core =
    s.onItsOwn()
      .revoke(if (Set("disabled", "hand_changed").contains(reason)) "input_retired" else "input_lost")
      .end(reason)

  pure def retire(s: Core, reason: str): Core =
    if (not(s.isListed())) s
    else { ...s, stage: "failed", heard: false, ready: false, holdLeft: OFF }.lose(reason)

  pure def leave(s: Core): Core = if (s.isUp()) { ...s, program: "closing", programLeft: STOP } else s

  pure def settle(s: Core): Core =
    if (s.stage == "failed") s.leave()
    else if (s.stage != "disabled" and s.program == "gone")
      { ...s, program: "starting", programLeft: START, launches: s.launches + 1 }
    else s

  pure def want(s: Core, hand: str): Core = {
    val left = s.retire(if (hand == "none") "disabled" else "hand_changed").leave()
    {
      ...left, wanted: hand, stage: if (hand == "none") "disabled" else "starting", current: 0,
      starts: left.starts.union(Set(left.last)), result: if (hand == "none") 0 else left.result,
    }
  }

  pure def nowReady(s: Core, id: int): Core =
    if (not(s.ready)) s
    else { ...s, newest: id, phase: "listening", listenLeft: LISTENING }.answer(id, "ready")

  pure def reach(s: Core, id: int): Core = {
    val asked = {
      ...{ ...s, stage: "candidate", current: id, last: id, holdLeft: HOLD + GRACE, heard: false, ready: false }
        .end("superseded"),
      command: id, sealed: false, commandLeft: OFF, sound: 0, away: true, awayLeft: OFF,
    }
    if (s.reserved) asked.end("configuration_unavailable") else { ...asked, listened: id }
  }

  pure def isLate(s: Core): bool = s.holdLeft <= GRACE

  pure def admit(s: Core): Core = {
    val meant = { ...s, stage: "admitted", ready: s.heard }.revoke("superseded")
    if (s.command == 0) meant
    else {
      ...meant, authority: "speaking", holder: s.current, recognitions: s.recognitions + 1,
    }.nowReady(s.current)
  }

  pure def letGo(s: Core): Core = {
    val free = { ...s, stage: "released", heard: false, ready: false, holdLeft: OFF }
    if (s.command == 0) free
    else if (not(s.ready)) free.end("microphone_not_ready")
    else {
      val kept = { ...free, sealed: true, commandLeft: RECOGNIZE, newest: s.command }.giveBack()
      if (s.phase == "listening") { ...kept, phase: "heard", listenLeft: OFF } else kept
    }
  }

  pure def giveUp(s: Core, reason: str): Core =
    { ...s, stage: "cancelled", heard: false, ready: false, holdLeft: OFF }.end(reason)

  pure def loseController(s: Core, reason: str): Core =
    { ...s, stage: "lost", current: 0, heard: false, ready: false, holdLeft: OFF }.lose(reason)

  pure def records(s: Core, id: int): bool = s.command == id and not(s.sealed)

  pure def open(s: Core, id: int): Core =
    if (not(s.records(id))) s
    else {
      val listening = { ...s, heard: true, ready: s.stage == "admitted" }
      if (s.ready) listening else listening.nowReady(id)
    }

  pure def hear(s: Core, id: int, time: int): Core =
    if (not(s.records(id))) s
    else if (s.sound + time > HOLD) s.end("limit")
    else { ...s, sound: s.sound + time }

  pure def reserve(s: Core, reserved: bool): Core = {
    val told = { ...s, reserved: reserved }
    if (reserved and not(s.sealed)) told.end("microphone_failed") else told
  }

  pure def understand(s: Core, id: int, clear: bool): Core =
    if (s.command != id) s
    else if (not(clear) or not(s.sealed)) s.end("recognition_failed")
    else {
      ...s, command: 0, sealed: false, commandLeft: OFF, sound: 0,
      authority: "deciding", holder: id, questions: s.questions + 1,
    }

  pure def decide(s: Core, id: int, accepted: bool): Core =
    if (s.authority != "deciding" or s.holder != id) s
    else if (accepted) { ...s, authority: "running", runLeft: RUN, runs: s.runs + 1 }
    else { ...s, authority: "none" }.tell(id, "check")

  pure def finish(s: Core, id: int, well: bool): Core =
    if (s.authority != "running" or s.holder != id) s
    else { ...s, authority: "none", runLeft: OFF }.tell(id, if (well) "applied" else "check")

  pure def less(left: int, time: int): int = if (left < 0) OFF else if (left < time) 0 else left - time

  pure def spend(s: Core, time: int): Core = {
    ...s,
    programLeft: s.programLeft.less(time), holdLeft: s.holdLeft.less(time), awayLeft: s.awayLeft.less(time),
    commandLeft: s.commandLeft.less(time), runLeft: s.runLeft.less(time), listenLeft: s.listenLeft.less(time),
  }

  pure def soonest(s: Core, most: int): int =
    Set(s.programLeft, s.holdLeft, s.awayLeft, s.commandLeft, s.runLeft, s.listenLeft)
      .filter(left => left >= 0).fold(most, (least, left) => if (left < least) left else least)

  pure def programAlarm(s: Core): Core =
    if (s.programLeft != 0) s
    else if (s.program == "starting") s.retire("startup_timeout")
    else if (s.program == "closing") { ...s, program: "killed", programLeft: OFF }
    else { ...s, programLeft: OFF }

  pure def alarms(s: Core): Core = {
    val one = s.programAlarm()
    val two = if (one.holdLeft == 0) one.retire("turn_timeout") else one
    val three = if (two.awayLeft == 0) two.giveBack() else two
    val four = if (three.commandLeft == 0) three.end("sealed_timeout") else three
    val five = if (four.runLeft == 0) { ...four, runLeft: OFF, stops: four.stops + 1 } else four
    val six = if (five.listenLeft == 0) { ...five, listenLeft: OFF, phase: "idle" } else five
    six.settle()
  }

  pure def advance(s: Core, time: int): Core =
    range(0, 10).foldl({ core: s, left: time }, (r, _) => {
      val passed = r.core.soonest(r.left)
      { core: r.core.spend(passed).alarms(), left: r.left - passed }
    }).core

  action happens(after: Core): bool = all {
    c' = after,
    unopened' = if (after.listened != c.listened) unopened.union(Set(after.listened)) else unopened,
    unheard' = if (after.recognitions > c.recognitions) unheard.union(Set(after.command)) else unheard,
    undecided' = if (after.questions > c.questions) undecided.union(Set(after.holder)) else undecided,
    unfinished' = if (after.runs > c.runs) unfinished.union(Set(after.holder)) else unfinished,
    began' = if (after.stage == "admitted" and after.current > began) after.current else began,
  }

  action simply(after: Core): bool = all { made' = made, happens(after) }

  action init = all {
    c' = {
      wanted: "left", closing: false, reserved: false,
      program: "starting", programLeft: START, launches: 1,
      stage: "starting", current: 0, holdLeft: OFF, heard: false, ready: false,
      away: false, awayLeft: OFF, listened: 0, command: 0, sealed: false, commandLeft: OFF, sound: 0,
      authority: "none", holder: 0, runLeft: OFF,
      last: 0, starts: Set(), newest: 0, phase: "idle", listenLeft: OFF, result: 0,
      answered: 0, failed: false, written: false, sounds: 0, taps: 0, shows: 0, clears: 0, recognitions: 0, questions: 0, runs: 0, stops: 0,
    },
    made' = 0, unopened' = Set(), unheard' = Set(), undecided' = Set(), unfinished' = Set(), began' = 0,
  }

  action programStarts = all {
    c.program == "starting", c.stage == "starting",
    simply({ ...c, program: "running", programLeft: OFF, stage: "started" }),
  }

  action programEnds = all {
    c.program != "gone",
    simply((if (c.isUp()) { ...c, program: "gone", programLeft: OFF }.retire("child_exited")
      else { ...c, program: "gone", programLeft: OFF }).settle()),
  }

  action handIsFree = all {
    c.isUnconnected() or Set("released", "cancelled").contains(c.stage),
    simply({ ...c, stage: "rearmed", heard: false, ready: false }.giveBack()),
  }

  action controllerIsMissing = all {
    c.isUnconnected(), simply({ ...c, stage: "waiting", current: 0 }),
  }

  action handReaches = all { c.stage == "rearmed", made' = made + 1, happens(c.reach(made + 1)) }

  // Letting go never reached the program, for example because the controller was away.
  action buttonStillDown = all {
    c.program == "running", c.isListed(), c.stage != "rearmed",
    simply(c.retire("invalid_transition").settle()),
  }

  action gestureIsMeant = all {
    c.stage == "candidate", simply((if (c.isLate()) c.retire("turn_timeout") else c.admit()).settle()),
  }

  action handLetsGo = all {
    c.stage == "admitted", simply((if (c.isLate()) c.retire("turn_timeout") else c.letGo()).settle()),
  }

  action gestureEnds = {
    nondet reason = Set("outside", "brush", "limit").oneOf()
    all { c.isHolding(), reason == "brush" implies c.stage == "candidate", simply(c.giveUp(reason)) }
  }

  action controllerIsLost = all {
    c.isHolding() or Set("rearmed", "released", "cancelled").contains(c.stage),
    simply(c.loseController("tracking")),
  }

  action microphoneOpens = {
    nondet id = unopened.oneOf()
    all {
      unopened.size() > 0, made' = made, c' = c.open(id), unopened' = unopened.exclude(Set(id)),
      unheard' = unheard, undecided' = undecided, unfinished' = unfinished, began' = began,
    }
  }

  action microphoneEnds = {
    nondet reason = Set("microphone_failed", "microphone_interrupted").oneOf()
    all { c.listened != 0, simply(if (c.records(c.listened)) c.end(reason) else c) }
  }

  action soundComes = {
    nondet time = SOUNDS.oneOf()
    all { c.listened != 0, not(unopened.contains(c.listened)), simply(c.hear(c.listened, time)) }
  }

  action speechIsRecognized = {
    nondet id = unheard.oneOf()
    nondet clear = Set(true, true, false).oneOf()
    val after = c.understand(id, clear)
    all {
      unheard.size() > 0, made' = made, c' = after, unheard' = unheard.exclude(Set(id)), unopened' = unopened,
      undecided' = if (after.questions > c.questions) undecided.union(Set(id)) else undecided,
      unfinished' = unfinished, began' = began,
    }
  }

  action meaningIsDecided = {
    nondet id = undecided.oneOf()
    nondet accepted = Set(true, false).oneOf()
    val after = c.decide(id, accepted)
    all {
      undecided.size() > 0, made' = made, c' = after, undecided' = undecided.exclude(Set(id)), unopened' = unopened,
      unfinished' = if (after.runs > c.runs) unfinished.union(Set(id)) else unfinished,
      unheard' = unheard, began' = began,
    }
  }

  action commandIsCarriedOut = {
    nondet id = unfinished.oneOf()
    nondet well = Set(true, false).oneOf()
    all {
      unfinished.size() > 0, made' = made, c' = c.finish(id, well), unfinished' = unfinished.exclude(Set(id)),
      unopened' = unopened, unheard' = unheard, undecided' = undecided, began' = began,
    }
  }

  action settingChanges = {
    nondet hand = Set("none", "left", "right").oneOf()
    all { not(c.closing), hand != c.wanted, simply(c.want(hand).giveBack().settle()) }
  }

  action startsAgain = all {
    not(c.closing), simply((if (c.stage == "failed") c.want(c.wanted) else c).settle()),
  }

  action microphoneIsReserved = {
    nondet reserved = Set(true, false, false).oneOf()
    simply(c.reserve(reserved))
  }

  action appCloses = all { not(c.closing), simply({ ...c, closing: true }.revoke("host_stopping").want("none").giveBack().settle()) }

  action timePasses = {
    nondet milliseconds = TIMES.oneOf()
    simply(c.advance(milliseconds))
  }

  // Everything that can go wrong.
  action step = any {
    programStarts, programStarts, programEnds, handIsFree, handIsFree, handIsFree, controllerIsMissing, handReaches,
    handReaches, handReaches, buttonStillDown, gestureIsMeant, gestureIsMeant, gestureIsMeant, handLetsGo, handLetsGo,
    gestureEnds, controllerIsLost, microphoneOpens, microphoneOpens, microphoneOpens, microphoneEnds, soundComes,
    speechIsRecognized, speechIsRecognized, meaningIsDecided, meaningIsDecided, commandIsCarriedOut, settingChanges,
    startsAgain, microphoneIsReserved, appCloses, timePasses,
  }

  // One command after another, with only what belongs to a day of use.
  action busyStep = any {
    programStarts, handIsFree, handIsFree, handReaches, handReaches, gestureIsMeant, gestureIsMeant, microphoneOpens,
    microphoneOpens, handLetsGo, soundComes, speechIsRecognized, speechIsRecognized, meaningIsDecided, meaningIsDecided,
    commandIsCarriedOut, controllerIsLost, timePasses,
  }

  // Commands that mostly get to their end, some of them while the one before still runs.
  action calmStep = any {
    programStarts, handIsFree, all { unfinished.size() < 2, handReaches }, all { unopened.size() > 0, microphoneOpens },
    all { c.heard, gestureIsMeant }, all { c.heard, gestureIsMeant }, all { c.ready, handLetsGo },
    all { c.sealed, speechIsRecognized }, all { c.authority == "deciding", meaningIsDecided },
    all { c.authority == "deciding", meaningIsDecided }, commandIsCarriedOut, all { c.sealed, timePasses },
    all { c.authority == "running", c.stage == "candidate", gestureEnds },
  }

  // Until the hand is known to be free, what is said may still belong to the command.
  val holdStaysPrivate = Set("candidate", "admitted", "cancelled").contains(c.stage) implies c.away
  val microphoneComesBack = c.away implies or {
    c.awayLeft > 0,
    c.awayLeft == OFF and c.program == "running" and
      Set("candidate", "admitted", "cancelled", "released").contains(c.stage),
  }
  val reservedIsFree = c.reserved implies (c.command == 0 or c.sealed)
  val nothingOldRuns = c.authority != "none" implies c.holder == began
  val oldStaysSilent = c.result <= c.newest and (c.phase == "listening" implies c.newest == began)
  val failedIsEmpty = not(c.isListed()) implies and {
    c.command == 0,
    c.authority == "none" or (c.authority == "running" and c.runLeft == OFF),
  }
  val wordsFollowFailures = and {
    c.written implies c.failed, c.shows <= c.taps, c.clears <= c.shows, c.taps <= c.sounds,
  }
  val stillDownIsNoCommand = c.isHolding() implies c.current == made
  val silenceEnds = and {
    c.program == "starting" implies c.programLeft > 0,
    c.program == "closing" implies c.programLeft > 0,
    c.isHolding() implies c.holdLeft > 0,
    c.sealed implies c.commandLeft > 0,
    c.phase == "listening" implies c.listenLeft > 0,
  }
  val inOrder = c.runs <= c.questions and c.questions <= c.recognitions and c.recognitions <= made
  val offIsEmpty = c.stage == "disabled" implies not(c.away)
  val closedIsOff = c.closing implies c.stage == "disabled"

  val safe = and {
    holdStaysPrivate, microphoneComesBack, reservedIsFree, nothingOldRuns, oldStaysSilent, failedIsEmpty,
    wordsFollowFailures, stillDownIsNoCommand, silenceEnds, inOrder, offIsEmpty, closedIsOff,
  }

  val hasRun = c.authority == "none" and c.result != 0 and c.runs > 1
  val wasSuperseded = c.stops > 0 and c.authority == "speaking"
  val wasLateToHear = not(c.away) and unopened.size() > 0
}

module real {
  import voice(
    START = 5000, STOP = 1000, HOLD = 6000, GRACE = 250, RECOGNIZE = 90000, RUN = 60000,
    LISTENING = 20000, SOUNDS = Set(500, 2500, 6000), TIMES = Set(100, 100, 700, 1000, 5000, 6000, 20000, 60000)
  ).*
}

module small {
  import voice(
    START = 2, STOP = 1, HOLD = 2, GRACE = 1, RECOGNIZE = 3, RUN = 3, LISTENING = 2,
    SOUNDS = Set(1), TIMES = Set(1, 2)
  ).*
}
