module microphone {
  const LOOK: int
  const CALL: int
  const SOUND: int
  const RELEASE: int
  const SETTLED: int
  const RETRY: int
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
  var lostOnce: bool

  pure def ways(choice: str): List[str] =
    if (choice == "saved") ["wasapi", "converted", "mme"] else ["mme", "wasapi", "converted"]

  pure def devices(s: Core): List[str] = {
    val saved = if (s.wanted == "saved" and s.known.contains("saved")) ["saved"] else []
    if (s.knownDefault == "") saved else saved.append(s.knownDefault)
  }

  pure val NOTHING: Try = { device: "", way: "" }

  pure def attempt(s: Core): Try =
    s.devices().foldl(NOTHING, (found, device) =>
      ways(s.wanted).foldl(found, (f, way) =>
        if (f != NOTHING or s.failed.contains({ device: device, way: way })) f else { device: device, way: way }))

  pure def order(s: Core, what: str): Core = { ...s, orders: s.orders.append({ what: what, device: "", way: "" }) }

  pure def ask(s: Core): Core =
    if (s.asked) { ...s, stale: true } else { ...s.order("look"), asked: true, stale: false }

  pure def goOn(s: Core): Core = {
    val gone = { ...s, lives: false, called: false, device: "", way: "", heardFor: -1, patience: -1 }
    if (s.wanted == "") { ...gone, phase: "off" }
    else { ...(if (s.asked) gone else gone.ask()), phase: "looking", patience: LOOK }
  }

  pure def decide(s: Core): Core = {
    val n = s.attempt()
    if (n != NOTHING) {
      ...s, orders: s.orders.append({ what: "open", device: n.device, way: n.way }),
      phase: "calling", patience: CALL, device: n.device, way: n.way, lives: true, called: false, heardFor: -1,
    }
    else if (s.worked) { ...s, phase: "resting", patience: RETRY }
    else { ...s.order("failed"), phase: "failed", patience: -1 }
  }

  pure def streaming(s: Core): bool = Set("calling", "listening", "open").contains(s.phase)

  pure def part(s: Core): Core = { ...s.order("close"), phase: "leaving", patience: RELEASE, heardFor: -1 }

  pure def fails(s: Core): Core = { ...s, failed: s.failed.union(Set({ device: s.device, way: s.way })) }

  pure def alarm(s: Core): Core =
    if (s.phase == "looking") s.decide()
    else if (s.phase == "leaving") s.order("abandon").goOn()
    else if (s.phase == "resting") { ...s, failed: Set() }.goOn()
    else s.fails().part()

  pure def spend(s: Core, time: int): Core = {
    ...s,
    patience: if (s.patience < 0) -1 else s.patience - time,
    heardFor: if (s.heardFor < 0) -1 else if (s.heardFor + time > SETTLED) SETTLED else s.heardFor + time,
  }

  pure def advance(s: Core, time: int): Core = {
    val rung = range(0, 12).foldl({ core: s, left: time }, (r, _) =>
      if (r.core.patience >= 0 and r.core.patience <= r.left)
        { core: r.core.spend(r.core.patience).alarm(), left: r.left - r.core.patience }
      else r)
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
    c' = { ...after, stage: after.told() },
    twoAtOnce' = (twoAtOnce or after.opens() and c.lives and not(streamGone) and not(after.says("abandon"))),
    openedUnwanted' = (openedUnwanted or after.opens() and after.wanted == ""),
    gaveUpEarly' = (gaveUpEarly or after.says("failed") and
      after.devices().indices().exists(i => Set("wasapi", "converted", "mme").exists(way =>
        not(after.failed.contains({ device: after.devices()[i], way: way }))))),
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
      worked: false, failed: Set(), known: Set(), knownDefault: "", asked: false, stale: false, orders: [], stage: "off",
    },
    twoAtOnce' = false, openedUnwanted' = false, gaveUpEarly' = false, lostOnce' = false,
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
    else if (s.streaming() and answered.attempt().device != s.device) answered.part()
    else answered
  }

  action windowsAnswers = all {
    c.asked,
    happens({
      ...c.quiet(), known: present, knownDefault: default,
      failed: c.failed.filter(t => present.contains(t.device)),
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
      if (c.phase == "listening") { ...c.quiet(), phase: "open", patience: -1, heardFor: 0, worked: true }
      else c.quiet(), false),
    unchangedWorld,
  }

  action streamEnds = all {
    c.lives,
    happens({
      val s = c.quiet()
      if (s.phase == "leaving") s.goOn()
      else if (s.phase == "open" and s.heardFor >= SETTLED) { ...s, failed: Set() }.goOn()
      else s.fails().goOn()
    }, true),
    unchangedWorld,
  }

  action timePasses = {
    nondet milliseconds = PASSING_TIMES.oneOf()
    all { happens(c.quiet().advance(milliseconds), false), unchangedWorld }
  }

  action step = any {
    userWants, userStops, windowsAnswers, windowsGivesNoList, deviceAppears, deviceGoes, defaultMoves,
    callReturns, soundArrives, streamEnds, timePasses,
  }

  action talkingStep = any {
    userWants, windowsAnswers, windowsAnswers, deviceAppears, deviceGoes, callReturns, soundArrives, streamEnds, timePasses,
  }

  val oneStream = not(twoAtOnce)
  val openedOnlyWhenWanted = not(openedUnwanted)
  val everyWayWasTried = not(gaveUpEarly)
  val openMeansSound = c.phase == "open" implies c.lives and c.called and c.heardFor >= 0
  val somethingGoesOn = c.wanted != "" implies or { c.phase == "open", c.phase == "failed", c.patience > 0 }
  val stopEnds = c.wanted == "" implies Set("off", "leaving").contains(c.phase)
  val offIsReleased = c.phase == "off" implies not(c.lives)
  val lostIsReopened = c.worked implies c.phase != "failed"
  val bestDevice = c.phase == "open" and not(c.asked) implies c.attempt().device == c.device

  val safe = and {
    oneStream, openedOnlyWhenWanted, everyWayWasTried, openMeansSound, somethingGoesOn, stopEnds, offIsReleased,
    lostIsReopened, bestDevice,
  }

  val endsOnMme = c.phase == "open" and c.wanted == "saved" and c.way == "mme"
  val fellBack = c.phase == "open" and c.wanted == "saved" and c.device == "other"
  val cameBack = c.phase == "open" and lostOnce and c.device == "saved"
  val gaveUp = c.phase == "failed" and c.failed.size() == 6
  val abandoned = c.says("abandon")
  val rests = c.phase == "resting"
}

module real {
  import microphone(
    LOOK = 5000, CALL = 5000, SOUND = 3000, RELEASE = 800, SETTLED = 5000, RETRY = 2000,
    PASSING_TIMES = Set(100, 800, 2000, 3000, 5000, 8000)
  ).*
}

module small {
  import microphone(LOOK = 3, CALL = 3, SOUND = 2, RELEASE = 1, SETTLED = 3, RETRY = 2, PASSING_TIMES = Set(1, 3)).*
}
