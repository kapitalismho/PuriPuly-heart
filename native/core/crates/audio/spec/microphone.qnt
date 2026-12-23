module microphone {
  const LOOK: int
  const CALL: int
  const SOUND: int
  const RELEASE: int
  const SETTLED: int
  const RETRY: int
  const STALL: int
  const PATIENCE: int
  const RETURNS: List[int]
  const PASSING_TIMES: Set[int]

  type Try = { device: str, way: str }
  type Order = { what: str, device: str, way: str }

  type Core = {
    wanted: str,
    phase: str,
    patience: int,
    device: str,
    way: str,
    lives: bool,
    called: bool,
    heardFor: int,
    worked: bool,
    failed: Set[Try],
    refused: Set[Try],
    stuck: Set[Try],
    asking: Try,
    askingFor: int,
    probeIn: int,
    patient: int,
    returns: int,
    known: Set[str],
    knownDefault: str,
    asked: bool,
    stale: bool,
    orders: List[Order],
    stage: str,
  }

  var c: Core
  var present: Set[str]
  var default: str

  var twoAtOnce: bool
  var openedUnwanted: bool
  var gaveUpEarly: bool
  var fellBackEarly: bool
  var calledHung: bool
  var lostOnce: bool

  pure def ways(choice: str): List[str] =
    if (choice == "saved") ["wasapi", "converted", "mme"] else ["mme", "wasapi", "converted"]

  pure def savedOf(s: Core): str =
    if (s.wanted != "saved") s.knownDefault else if (s.known.contains("saved")) "saved" else ""

  pure def devices(s: Core): List[str] = {
    val saved = if (s.savedOf() == "") [] else [s.savedOf()]
    if (s.knownDefault == "" or saved != [] and s.patient > 0) saved else saved.append(s.knownDefault)
  }

  pure val NOTHING: Try = { device: "", way: "" }

  pure def hangs(s: Core, call: Try): bool = s.stuck.contains(call) or s.asking == call

  pure def attempt(s: Core): Try =
    s.devices().foldl(NOTHING, (found, device) =>
      ways(s.wanted).foldl(found, (f, way) => {
        val call = { device: device, way: way }
        if (f != NOTHING or s.failed.contains(call) or s.hangs(call)) f else call
      }))

  pure def order(s: Core, what: str): Core = { ...s, orders: s.orders.append({ what: what, device: "", way: "" }) }

  pure def ask(s: Core): Core =
    if (s.asked) { ...s, stale: true } else { ...s.order("look"), asked: true, stale: false }

  pure def goOn(s: Core): Core = {
    val gone = { ...s, lives: false, called: false, device: "", way: "", heardFor: -1, patience: -1, probeIn: -1 }
    if (s.wanted == "") { ...gone, phase: "off" }
    else { ...(if (s.asked) gone else gone.ask()), phase: "looking", patience: LOOK }
  }

  pure def decide(s: Core): Core = {
    val n = s.attempt()
    if (n != NOTHING) {
      ...s, orders: s.orders.append({ what: "open", device: n.device, way: n.way }),
      phase: "calling", patience: CALL, device: n.device, way: n.way, lives: true, called: false, heardFor: -1,
    }
    else if (s.worked) {
      ...s.order(if (s.patient > 0) "nothing yet" else "nothing"),
      phase: "resting", patience: if (s.patient > 0 and s.patient < RETRY) s.patient else RETRY,
    }
    else { ...s.order("failed"), phase: "failed", patience: -1 }
  }

  pure def streaming(s: Core): bool = Set("calling", "listening", "open").contains(s.phase)

  pure def part(s: Core): Core =
    { ...s.order("close"), phase: "leaving", patience: RELEASE, heardFor: -1, probeIn: -1 }

  pure def fails(s: Core): Core = { ...s, failed: s.failed.union(Set({ device: s.device, way: s.way })) }

  pure def forgets(s: Core): Core = { ...s, failed: Set(), refused: Set() }

  pure def lose(s: Core): Core = {
    val settled = s.heardFor >= SETTLED
    val waits = s.heardFor >= 0 and s.device == s.savedOf() and (settled or s.patient < 0)
    val lost = if (waits) { ...s, patient: PATIENCE, returns: if (settled) 0 else s.returns } else s
    if (settled) lost.forgets()
    else { ...lost.fails(), refused: lost.refused.union(Set({ device: s.device, way: s.way })) }
  }

  pure def prefer(s: Core): Core = if (s.attempt().device == s.device) s else s.part()

  pure def reconsider(s: Core): Core =
    if (s.phase == "resting" and s.attempt() != NOTHING) s.goOn()
    else if (s.streaming() and not(s.asked)) s.prefer()
    else s

  pure def standsInFor(s: Core, device: str): bool =
    s.phase == "open" and device == s.savedOf() and s.device != device

  pure def refuses(s: Core): bool =
    s.savedOf() != "" and s.savedOf() != s.device and s.refused.exists(call => call.device == s.savedOf())

  pure def nextProbe(s: Core, after: str): Try =
    if (s.savedOf() == "" or s.savedOf() == s.device) NOTHING
    else
      ways(s.wanted).foldl({ past: after == "", found: NOTHING }, (f, way) => {
        val call = { device: s.savedOf(), way: way }
        if (not(f.past)) { ...f, past: way == after }
        else if (f.found == NOTHING and s.refused.contains(call) and not(s.hangs(call))) { ...f, found: call }
        else f
      }).found

  pure def probe(s: Core, after: str): Core = {
    val call = s.nextProbe(after)
    if (call == NOTHING or s.asking != NOTHING) { ...s, probeIn: RETRY }
    else {
      ...s, orders: s.orders.append({ what: "probe", device: call.device, way: call.way }),
      asking: call, askingFor: CALL, probeIn: -1,
    }
  }

  pure def awake(s: Core): bool = s.phase != "off" and s.phase != "failed"

  pure def tireOfAsking(s: Core): Core =
    if (not(s.awake()) or s.asking == NOTHING or s.askingFor > 0) s
    else {
      val call = s.asking
      val left = { ...s, stuck: s.stuck.union(Set(call)), asking: NOTHING, askingFor: -1 }
      if (s.standsInFor(call.device)) { ...left, probeIn: 0 } else left
    }

  pure def phaseEnds(s: Core): Core =
    if (s.phase == "looking") s.decide()
    else if (s.phase == "leaving")
      { ...s.order("abandon"), stuck: s.stuck.union(Set({ device: s.device, way: s.way })) }.goOn()
    else if (s.phase == "resting") s.forgets().goOn()
    else if (s.phase == "open") s.order("stalled").lose().part()
    else s.fails().part()

  pure def alarm(s: Core): Core = {
    val asked = s.tireOfAsking()
    if (asked.patience == 0) asked.phaseEnds() else if (asked.probeIn == 0) asked.probe("") else asked
  }

  pure def count(timer: int, time: int): int =
    if (timer < 0) -1 else if (timer < time) 0 else timer - time

  pure def spend(s: Core, time: int): Core = {
    ...s,
    patience: s.patience.count(time),
    probeIn: s.probeIn.count(time),
    askingFor: s.askingFor.count(time),
    patient: s.patient.count(time),
    heardFor: if (s.heardFor < 0) -1 else if (s.heardFor + time > SETTLED) SETTLED else s.heardFor + time,
  }

  pure def nextWake(s: Core): int =
    if (not(s.awake())) -1
    else [s.patience, s.probeIn, s.askingFor].foldl(-1, (first, timer) =>
      if (timer < 0 or first >= 0 and first < timer) first else timer)

  pure def advance(s: Core, time: int): Core = {
    val rung = range(0, 24).foldl({ core: s, left: time }, (r, _) => {
      val wake = r.core.nextWake()
      if (wake >= 0 and wake <= r.left) { core: r.core.spend(wake).alarm(), left: r.left - wake } else r
    })
    rung.core.spend(rung.left)
  }

  pure def told(s: Core): str =
    if (s.phase == "failed") "failed"
    else if (s.wanted == "") "off"
    else if (s.phase == "open") "open"
    else if (s.worked) "lost"
    else "opening"

  pure def says(s: Core, what: str): bool = s.orders.indices().exists(i => s.orders[i].what == what)
  pure def opens(s: Core): bool = s.says("open")

  pure def quiet(s: Core): Core = { ...s, orders: [] }

  action happens(after: Core, streamGone: bool): bool = all {
    val settled = if (after.asking != NOTHING and after.askingFor == 0 and after.awake()) after.alarm() else after
    c' = { ...settled, stage: settled.told() },
    twoAtOnce' = (twoAtOnce or after.opens() and c.lives and not(streamGone) and not(after.says("abandon"))),
    openedUnwanted' = (openedUnwanted or after.opens() and after.wanted == ""),
    gaveUpEarly' = (gaveUpEarly or after.says("failed") and
      after.devices().indices().exists(i => Set("wasapi", "converted", "mme").exists(way =>
        not(after.failed.contains({ device: after.devices()[i], way: way })) and
          not(after.hangs({ device: after.devices()[i], way: way }))))),
    fellBackEarly' = (fellBackEarly or after.patient > 0 and after.savedOf() != "" and
      after.orders.indices().exists(i => after.orders[i].what == "open" and after.orders[i].device != after.savedOf())),
    calledHung' = (calledHung or after.orders.indices().exists(i =>
      Set("open", "probe").contains(after.orders[i].what) and
        c.stuck.intersect(after.stuck).contains({ device: after.orders[i].device, way: after.orders[i].way }))),
    lostOnce' = (lostOnce or c.phase == "open" and streamGone),
  }

  action unchangedWorld = all { present' = present, default' = default }

  action init = {
    nondet there = Set(Set("saved", "other"), Set("saved"), Set("other"), Set()).oneOf()
    all {
    present' = there,
    default' = if (there.contains("other")) "other" else if (there.contains("saved")) "saved" else "",
    c' = {
      wanted: "", phase: "off", patience: -1, device: "", way: "", lives: false, called: false, heardFor: -1,
      worked: false, failed: Set(), refused: Set(), stuck: Set(), asking: NOTHING, askingFor: -1, probeIn: -1,
      patient: -1, returns: 0, known: Set(), knownDefault: "", asked: false, stale: false, orders: [], stage: "off",
    },
    twoAtOnce' = false, openedUnwanted' = false, gaveUpEarly' = false, lostOnce' = false,
    fellBackEarly' = false, calledHung' = false,
    }
  }

  pure def wants(s: Core, choice: str): Core =
    if (s.wanted == choice and s.phase != "failed") s
    else {
      val chosen = {
        ...s,
        wanted: choice,
        worked: s.worked and s.wanted != "",
        failed: if (choice == "") s.failed else Set(),
        refused: if (choice == "") s.refused else Set(),
        patient: if (choice == "") s.patient else -1,
        returns: if (choice == "") s.returns else 0,
      }
      if (s.streaming()) chosen.part() else if (s.phase == "leaving") chosen else chosen.goOn()
    }

  action userWants = {
    nondet choice = Set("saved", "default").oneOf()
    all { happens(c.quiet().wants(choice), false), unchangedWorld }
  }

  action userStops = all { happens(c.quiet().wants(""), false), unchangedWorld }

  pure def listed(s: Core): Core = {
    val answered = { ...s, asked: false, stale: false }
    if (s.stale) answered.ask()
    else if (s.phase == "looking" or s.phase == "resting" and answered.attempt() != NOTHING) answered.decide()
    else if (s.streaming()) answered.prefer()
    else answered
  }

  action windowsAnswers = all {
    c.asked,
    happens({
      ...c.quiet(), known: present, knownDefault: default,
      failed: c.failed.filter(t => present.contains(t.device)),
      refused: c.refused.filter(t => present.contains(t.device)),
    }.listed(), false),
    unchangedWorld,
  }

  action windowsGivesNoList = all { c.asked, happens(c.quiet().listed(), false), unchangedWorld }

  action deviceAppears = {
    nondet device = Set("saved", "other").oneOf()
    all {
      not(present.contains(device)),
      present' = present.union(Set(device)),
      default' = if (default == "") device else default,
      happens(c.quiet().ask(), false),
    }
  }

  action deviceGoes = {
    nondet device = present.oneOf()
    val left = present.exclude(Set(device))
    all {
      present' = left,
      default' = if (default != device) default else if (left.contains("other")) "other" else if (left.contains("saved")) "saved" else "",
      happens(c.quiet().ask(), false),
    }
  }

  action defaultMoves = {
    nondet device = present.oneOf()
    all { present' = present, default' = device, happens(c.quiet().ask(), false) }
  }

  action callReturns = all {
    c.lives, not(c.called),
    happens(
      if (c.phase == "calling") { ...c.quiet(), called: true, phase: "listening", patience: SOUND }
      else { ...c.quiet(), called: true }, false),
    unchangedWorld,
  }

  action soundArrives = all {
    c.lives, c.called,
    happens(
      if (c.phase == "listening") {
        val heard = { ...c.quiet(), phase: "open", patience: STALL, heardFor: 0, worked: true }
        { ...heard, probeIn: if (heard.refuses()) RETURNS[heard.returns] else -1 }
      }
      else c.quiet(), false),
    unchangedWorld,
  }

  action soundGoesOn = all { c.phase == "open", happens({ ...c.quiet(), patience: STALL }, false), unchangedWorld }

  action streamBreaks = all { c.streaming(), happens(c.quiet().lose().part(), false), unchangedWorld }

  action streamEnds = all {
    c.lives,
    happens(if (c.phase == "leaving") c.quiet().goOn() else c.quiet().lose().goOn(), true),
    unchangedWorld,
  }

  action probeAnswers = {
    nondet works = Set(true, false).oneOf()
    val call = c.asking
    val answered = { ...c.quiet(), asking: NOTHING, askingFor: -1 }
    all {
      call != NOTHING,
      happens(
        if (not(answered.standsInFor(call.device))) answered.reconsider()
        else if (not(works))
          {
            ...answered,
            failed: c.failed.union(Set(call)), refused: c.refused.union(Set(call)),
          }.probe(call.way)
        else {
          ...answered, returns: if (c.returns < 2) c.returns + 1 else 2,
          failed: c.failed.exclude(Set(call)), refused: c.refused.exclude(Set(call)),
        }.part(), false),
      unchangedWorld,
    }
  }

  action hungCallReturns = all {
    c.stuck != Set(),
    nondet call = c.stuck.oneOf()
    val freed = { ...c.quiet(), stuck: c.stuck.exclude(Set(call)) }
    happens(freed.reconsider(), false),
    unchangedWorld,
  }

  action timePasses = {
    nondet milliseconds = PASSING_TIMES.oneOf()
    all { happens(c.quiet().advance(milliseconds), false), unchangedWorld }
  }

  action step = any {
    userWants, userStops, windowsAnswers, windowsGivesNoList, deviceAppears, deviceGoes, defaultMoves,
    callReturns, soundArrives, soundGoesOn, streamBreaks, streamEnds, probeAnswers, hungCallReturns, timePasses,
  }

  action talkingStep = any {
    userWants,
    windowsAnswers, windowsAnswers, callReturns, soundArrives, soundGoesOn, streamEnds, probeAnswers, hungCallReturns,
    timePasses, timePasses,
  }

  val oneStream = not(twoAtOnce)
  val openedOnlyWhenWanted = not(openedUnwanted)
  val everyWayWasTried = not(gaveUpEarly)
  val openMeansSound = c.phase == "open" implies c.lives and c.called and c.heardFor >= 0
  val somethingGoesOn = c.wanted != "" implies or { c.phase == "failed", c.patience > 0 }
  val stopEnds = c.wanted == "" implies Set("off", "leaving").contains(c.phase)
  val offIsReleased = c.phase == "off" implies not(c.lives)
  val lostIsReopened = c.worked implies c.phase != "failed"
  val bestDevice = c.phase == "open" and not(c.asked) implies c.attempt().device == c.device

  val patientAfterLoss = not(fellBackEarly)
  val hungCallsAreLeftAlone = not(calledHung)
  val asksForTheSavedOne =
    c.phase == "open" and not(c.asked) and c.refuses() implies c.probeIn > 0 or c.asking != NOTHING

  val safe = and {
    patientAfterLoss, hungCallsAreLeftAlone, asksForTheSavedOne,
    oneStream, openedOnlyWhenWanted, everyWayWasTried, openMeansSound, somethingGoesOn, stopEnds, offIsReleased,
    lostIsReopened, bestDevice,
  }

  val endsOnMme = c.phase == "open" and c.wanted == "saved" and c.way == "mme"
  val fellBack = c.phase == "open" and c.wanted == "saved" and c.device == "other"
  val cameBack = c.phase == "open" and lostOnce and c.device == "saved"
  val gaveUp = c.phase == "failed" and c.failed.size() == 6
  val abandoned = c.says("abandon")
  val rests = c.phase == "resting"
  val stalls = c.says("stalled")
  val returns = c.returns > 0 and c.phase == "open" and c.device == "saved" and c.wanted == "saved"
  val asksInVain = c.returns == 2
}

module real {
  import microphone(
    LOOK = 5000, CALL = 5000, SOUND = 3000, RELEASE = 800, SETTLED = 5000, RETRY = 2000,
    STALL = 3000, PATIENCE = 6000, RETURNS = [2000, 10000, 60000],
    PASSING_TIMES = Set(100, 800, 2000, 3000, 8000)
  ).*
}
