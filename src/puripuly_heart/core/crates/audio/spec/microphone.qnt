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
  const TALKING_TIMES: Set[int]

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
    saved: bool,
    heardFor: int,
    worked: bool,
    refused: Set[Try],
    silent: Set[Try],
    hung: Set[Try],
    stuck: Set[Try],
    asking: Try,
    askingFor: int,
    probeIn: int,
    patient: int,
    returns: int,
    returning: bool,
    deaf: int,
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
  var askedTooSoon: bool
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

  pure def failed(s: Core): Set[Try] = s.refused.union(s.silent).union(s.hung)

  pure def hangs(s: Core, call: Try): bool = s.stuck.contains(call) or s.asking == call

  pure def attempt(s: Core): Try =
    s.devices().foldl(NOTHING, (found, device) =>
      ways(s.wanted).foldl(found, (f, way) => {
        val call = { device: device, way: way }
        if (f != NOTHING or s.failed().contains(call) or s.hangs(call)) f else call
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
      saved: n.device == s.savedOf(),
    }
    else if (s.worked) {
      ...s.order(if (s.patient > 0) "nothing yet" else "nothing"),
      phase: "resting", patience: if (s.patient > 0 and s.patient < RETRY) s.patient else RETRY,
    }
    else { ...s.order("failed"), phase: "failed", patience: -1 }
  }

  pure def streaming(s: Core): bool = Set("calling", "listening", "open").contains(s.phase)

  pure def forgives(s: Core): Core =
    if (s.phase == "open" and s.saved and s.heardFor >= SETTLED) { ...s, returns: 0, deaf: 0 } else s

  pure def part(s: Core): Core = {
    ...s.forgives().order("close"),
    phase: "leaving", patience: RELEASE, heardFor: -1, probeIn: -1, returning: false,
  }

  pure def refuses(s: Core, call: Try): Core = {
    ...s, refused: s.refused.union(Set(call)), silent: s.silent.exclude(Set(call)), hung: s.hung.exclude(Set(call)),
  }

  pure def comesBack(s: Core, call: Try): Core = if (s.hung.contains(call)) s.refuses(call) else s

  pure def saysNothing(s: Core): Core = {
    val call = Set({ device: s.device, way: s.way })
    val deaf = { ...s, deaf: if (s.returning) s.deaf + 1 else s.deaf }
    if (s.phase == "calling") { ...deaf, hung: s.hung.union(call) } else { ...deaf, silent: s.silent.union(call) }
  }

  pure def forgets(s: Core): Core = { ...s, refused: Set(), silent: Set(), hung: Set() }

  pure def lose(s: Core): Core = {
    val settled = s.heardFor >= SETTLED
    val waits = s.heardFor >= 0 and s.saved and (settled or s.patient < 0)
    val left = { ...s.forgives(), returning: false }
    val lost = if (waits) { ...left, patient: PATIENCE } else left
    if (settled) lost.forgets() else lost.refuses({ device: s.device, way: s.way })
  }

  pure def prefer(s: Core): Core = if (s.attempt().device == s.device) s else s.part()

  pure def reconsider(s: Core): Core =
    if (s.phase == "resting" and s.attempt() != NOTHING) s.goOn()
    else if (s.streaming() and not(s.asked)) s.prefer()
    else s

  pure def standsInFor(s: Core, device: str): bool =
    s.phase == "open" and device == s.savedOf() and s.device != device

  pure def questions(s: Core, faults: Set[Try]): bool =
    s.savedOf() != "" and s.savedOf() != s.device and s.deaf < 3 and faults.exists(call => call.device == s.savedOf())

  pure def asksOn(s: Core): bool = s.questions(s.refused.union(s.silent))

  pure def nextQuestion(s: Core, earliest: int): int =
    if (s.phase != "open" or not(s.asksOn())) -1
    else {
      val left = (if (s.questions(s.refused)) RETURNS[s.returns] else RETURNS[2]) - s.heardFor
      if (left > earliest) left else earliest
    }

  pure def plan(s: Core): Core = if (s.probeIn >= 0) s else { ...s, probeIn: s.nextQuestion(0) }

  pure def nextProbe(s: Core, after: str): Try =
    if (not(s.asksOn())) NOTHING
    else
      ways(s.wanted).foldl({ past: after == "", found: NOTHING }, (f, way) => {
        val call = { device: s.savedOf(), way: way }
        if (not(f.past)) { ...f, past: way == after }
        else if (f.found == NOTHING and not(s.hangs(call)) and
          (s.refused.contains(call) or s.heardFor >= RETURNS[2] and s.silent.contains(call))) { ...f, found: call }
        else f
      }).found

  pure def probe(s: Core, after: str): Core = {
    val call = s.nextProbe(after)
    if (call == NOTHING and after != "") {
      val tries = if (s.returns < 2) s.returns + 1 else 2
      val tried = { ...s, returns: tries }
      { ...tried, probeIn: tried.nextQuestion(RETURNS[tries]) }
    } else if (call == NOTHING or s.asking != NOTHING) { ...s, probeIn: s.nextQuestion(RETRY) }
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
    else s.saysNothing().part()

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
    heardFor: if (s.heardFor < 0) -1 else if (s.heardFor + time > RETURNS[2]) RETURNS[2] else s.heardFor + time,
  }

  pure def nextWake(s: Core): int =
    if (not(s.awake())) -1
    else [s.patience, s.probeIn, s.askingFor].foldl(-1, (first, timer) =>
      if (timer < 0 or first >= 0 and first < timer) first else timer)

  pure def advance(s: Core, time: int): Core = {
    val rung = range(0, 48).foldl({ core: s, left: time }, (r, _) => {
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

  action happens(reached: Core, streamGone: bool): bool = {
    val rings = reached.awake() and
      (reached.probeIn == 0 or reached.asking != NOTHING and reached.askingFor == 0)
    val after = if (rings) reached.alarm() else reached
    all {
    c' = { ...after, stage: after.told() },
    twoAtOnce' = (twoAtOnce or after.opens() and c.lives and not(streamGone) and not(after.says("abandon"))),
    openedUnwanted' = (openedUnwanted or after.opens() and after.wanted == ""),
    gaveUpEarly' = (gaveUpEarly or after.says("failed") and
      after.devices().indices().exists(i => Set("wasapi", "converted", "mme").exists(way =>
        not(after.failed().contains({ device: after.devices()[i], way: way })) and
          not(after.hangs({ device: after.devices()[i], way: way }))))),
    fellBackEarly' = (fellBackEarly or after.patient > 0 and after.savedOf() != "" and
      after.orders.indices().exists(i => after.orders[i].what == "open" and after.orders[i].device != after.savedOf())),
    calledHung' = (calledHung or after.orders.indices().exists(i =>
      Set("open", "probe").contains(after.orders[i].what) and
        c.stuck.intersect(after.stuck).contains({ device: after.orders[i].device, way: after.orders[i].way }))),
    askedTooSoon' = (askedTooSoon or c.asking == NOTHING and after.says("probe") and
      after.phase == "open" and after.heardFor < RETURNS[after.returns]),
    lostOnce' = (lostOnce or c.phase == "open" and streamGone),
    }
  }

  action unchangedWorld = all { present' = present, default' = default }

  action init = {
    nondet there = Set(Set("saved", "other"), Set("saved"), Set("other"), Set()).oneOf()
    all {
    present' = there,
    default' = if (there.contains("other")) "other" else if (there.contains("saved")) "saved" else "",
    c' = {
      wanted: "", phase: "off", patience: -1, device: "", way: "", lives: false, called: false, heardFor: -1,
      saved: false, returning: false, deaf: 0, worked: false, refused: Set(), silent: Set(), hung: Set(), stuck: Set(), asking: NOTHING, askingFor: -1, probeIn: -1,
      patient: -1, returns: 0, known: Set(), knownDefault: "", asked: false, stale: false, orders: [], stage: "off",
    },
    twoAtOnce' = false, openedUnwanted' = false, gaveUpEarly' = false, lostOnce' = false,
    fellBackEarly' = false, calledHung' = false, askedTooSoon' = false,
    }
  }

  pure def wants(s: Core, choice: str): Core =
    if (s.wanted == choice and s.phase != "failed") s
    else {
      val chosen = {
        ...s,
        wanted: choice,
        worked: s.worked and s.wanted != "",
        patient: if (choice == "") s.patient else -1,
        returns: if (choice == "") s.returns else 0,
        deaf: if (choice == "") s.deaf else 0,
      }
      val fresh = if (choice == "") chosen else chosen.forgets()
      if (s.streaming()) fresh.part() else if (s.phase == "leaving") fresh else fresh.goOn()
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
    else if (s.streaming()) answered.prefer().plan()
    else answered
  }

  action windowsAnswers = all {
    c.asked,
    happens({
      ...c.quiet(), known: present, knownDefault: default,
      refused: c.refused.filter(t => present.contains(t.device)),
      silent: c.silent.filter(t => present.contains(t.device)),
      hung: c.hung.filter(t => present.contains(t.device)),
      stuck: c.stuck.filter(t => present.contains(t.device)),
      asking: if (present.contains(c.asking.device)) c.asking else NOTHING,
      askingFor: if (present.contains(c.asking.device)) c.askingFor else -1,
      deaf: if (c.known == present and c.knownDefault == default) c.deaf else 0,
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
        { ...c.quiet(), phase: "open", patience: STALL, heardFor: 0, worked: true, returning: false }.plan()
      }
      else c.quiet(), false),
    unchangedWorld,
  }

  action soundGoesOn = all { c.phase == "open", happens({ ...c.quiet(), patience: STALL }, false), unchangedWorld }

  action streamBreaks = all { c.streaming(), happens(c.quiet().lose().part(), false), unchangedWorld }

  action streamEnds = all {
    c.lives,
    happens(if (c.phase == "leaving") c.quiet().comesBack({ device: c.device, way: c.way }).goOn() else c.quiet().lose().goOn(), true),
    unchangedWorld,
  }

  action probeAnswers = {
    nondet works = Set(true, false).oneOf()
    val call = c.asking
    val answered = { ...c.quiet(), asking: NOTHING, askingFor: -1 }
    all {
      call != NOTHING,
      happens(
        if (not(answered.standsInFor(call.device))) answered.reconsider().plan()
        else if (not(works))
          answered.refuses(call).probe(call.way)
        else {
          ...{
            ...answered, returns: if (c.returns < 2) c.returns + 1 else 2,
            refused: c.refused.exclude(Set(call)), silent: c.silent.exclude(Set(call)),
          }.part(),
          returning: true,
        }, false),
      unchangedWorld,
    }
  }

  action hungCallReturns = all {
    c.stuck != Set(),
    nondet call = c.stuck.oneOf()
    val freed = { ...c.quiet(), stuck: c.stuck.exclude(Set(call)) }
    happens(freed.comesBack(call).reconsider().plan(), false),
    unchangedWorld,
  }

  action timePasses = {
    nondet milliseconds = PASSING_TIMES.oneOf()
    all { happens(c.quiet().advance(milliseconds), false), unchangedWorld }
  }

  action talksOn = {
    nondet milliseconds = TALKING_TIMES.oneOf()
    val talked = { ...c.quiet(), patience: milliseconds + STALL }.advance(milliseconds)
    all { c.phase == "open", happens({ ...talked, patience: STALL }, false), unchangedWorld }
  }

  action step = any {
    userWants, userStops, windowsAnswers, windowsGivesNoList, deviceAppears, deviceGoes, defaultMoves,
    callReturns, soundArrives, soundGoesOn, streamBreaks, streamEnds, probeAnswers, hungCallReturns, timePasses,
    talksOn,
  }

  action talkingStep = any {
    userWants,
    windowsAnswers, windowsAnswers, callReturns, soundArrives, soundGoesOn, streamEnds, probeAnswers, hungCallReturns,
    timePasses, timePasses, talksOn,
  }

  action returningStep =
    if (c.wanted != "saved" or c.phase == "failed") any { userWants }
    else if (c.asked) any { windowsAnswers }
    else if (c.phase == "leaving") any { streamEnds, streamEnds, timePasses }
    else if (c.asking != NOTHING) any { probeAnswers, probeAnswers, talksOn, streamEnds }
    else if (c.phase == "calling") any { callReturns, callReturns, streamEnds, timePasses }
    else if (c.phase == "listening") any { soundArrives, timePasses, timePasses }
    else if (c.phase == "open") any { talksOn, talksOn, talksOn, streamEnds, hungCallReturns, deviceGoes }
    else any { timePasses, deviceAppears }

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
    c.phase == "open" and not(c.asked) and c.asksOn() implies c.probeIn > 0 or c.asking != NOTHING

  val returnsPause = not(askedTooSoon)
  val threeDeafReturnsAtMost = c.deaf <= 3

  val safe = and {
    returnsPause, threeDeafReturnsAtMost, patientAfterLoss, hungCallsAreLeftAlone, asksForTheSavedOne,
    oneStream, openedOnlyWhenWanted, everyWayWasTried, openMeansSound, somethingGoesOn, stopEnds, offIsReleased,
    lostIsReopened, bestDevice,
  }

  val endsOnMme = c.phase == "open" and c.wanted == "saved" and c.way == "mme"
  val fellBack = c.phase == "open" and c.wanted == "saved" and c.device == "other"
  val cameBack = c.phase == "open" and lostOnce and c.device == "saved"
  val gaveUp = c.phase == "failed" and c.failed().size() == 6
  val abandoned = c.says("abandon")
  val rests = c.phase == "resting"
  val stalls = c.says("stalled")
  val returns = c.returns > 0 and c.phase == "open" and c.device == "saved" and c.wanted == "saved"
  val asksInVain = c.returns == 2
  val deafReturn = c.deaf > 0
  val asksASilentWay = c.phase == "open" and c.asking != NOTHING and c.silent.contains(c.asking)
}

module real {
  import microphone(
    LOOK = 5000, CALL = 5000, SOUND = 3000, RELEASE = 800, SETTLED = 5000, RETRY = 2000,
    STALL = 3000, PATIENCE = 6000, RETURNS = [2000, 10000, 60000],
    PASSING_TIMES = Set(100, 800, 2000, 3000, 8000), TALKING_TIMES = Set(2000, 10000, 60000)
  ).*
}
