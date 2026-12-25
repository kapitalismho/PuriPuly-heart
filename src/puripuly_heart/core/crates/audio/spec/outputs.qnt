module outputs {
  const SETTLE: int
  const RETRY: int
  const PASSING_TIMES: Set[int]

  type World = {
    present: Set[str],
    default: str,
    refusing: Set[str],
    untold: bool,
  }

  type Core = {
    saved: str,
    captured: str,
    fallback: bool,
    broken: bool,
    lookIn: int,
    orders: List[str],
  }

  pure val OUTPUTS = Set("A", "B")

  var w: World
  var c: Core

  var leftWorking: bool
  var openedTwice: bool

  pure def wanted(world: World, saved: str): str =
    if (world.present.contains(saved)) saved else world.default

  pure def opening(output: str): str = if (output == "A") "open A" else "open B"

  pure def order(s: Core, what: str): Core = { ...s, orders: s.orders.append(what) }

  pure def leave(s: Core): Core =
    if (s.captured == "none") s
    else { ...s.order("close"), captured: "none", fallback: false, broken: false }

  pure def look(s: Core, world: World): Core = {
    val looked = { ...s.order("look"), lookIn: -1 }
    val want = world.wanted(s.saved)
    val isFallback = s.saved != "" and want != s.saved and want != "none"
    if (want != "none" and want == s.captured) { ...looked, fallback: isFallback }
    else if (want == "none") { ...looked, lookIn: if (s.captured == "none") RETRY else -1 }
    else if (world.refusing.contains(want)) { ...looked.order(opening(want)), lookIn: RETRY }
    else { ...looked.order(opening(want)), captured: want, fallback: isFallback, broken: false }
  }

  pure def pass(s: Core, world: World, time: int): Core =
    range(0, time).foldl(s, (now, _) =>
      if (now.lookIn < 0) now
      else {
        val later = { ...now, lookIn: now.lookIn - 1 }
        if (later.lookIn == 0) later.look(world) else later
      })

  pure def opens(orders: List[str]): int =
    orders.indices().filter(i => Set("open A", "open B").contains(orders[i])).size()

  pure def looks(orders: List[str]): int =
    orders.indices().filter(i => orders[i] == "look").size()

  pure def closes(orders: List[str]): bool = orders.indices().exists(i => orders[i] == "close")

  action coreDoes(after: Core): bool = all {
    c' = after,
    leftWorking' = (leftWorking or after.orders.closes() and w.present.contains(c.captured) and not(c.broken)),
    openedTwice' = (openedTwice or after.orders.opens() > after.orders.looks()),
  }

  action worldDoes(after: World): bool = all {
    w' = after,
    c' = { ...c, orders: [], broken: c.broken or not(after.present.contains(c.captured)) and c.captured != "none" },
    leftWorking' = leftWorking,
    openedTwice' = openedTwice,
  }

  action init = all {
    nondet saved = Set("", "A").oneOf()
    nondet present = Set(Set("A"), Set("B"), Set("A", "B")).oneOf()
    nondet default = present.oneOf()
    val world = { present: present, default: default, refusing: Set(), untold: false }
    all {
      w' = world,
      c' = {
        saved: saved, captured: world.wanted(saved), fallback: saved != "" and world.wanted(saved) != saved,
        broken: false, lookIn: -1, orders: [],
      },
    },
    leftWorking' = false,
    openedTwice' = false,
  }

  action outputGoes = all {
    w.present != Set(),
    nondet output = w.present.oneOf()
    val left = w.present.exclude(Set(output))
    nondet default = (if (left == Set()) Set("none") else if (w.default == output) left else Set(w.default)).oneOf()
    worldDoes({ ...w, present: left, default: default, untold: true }),
  }

  action outputComes = all {
    w.present != OUTPUTS,
    nondet output = OUTPUTS.exclude(w.present).oneOf()
    nondet leads = Set(true, false).oneOf()
    worldDoes({
      ...w, present: w.present.union(Set(output)), untold: true,
      default: if (leads or w.default == "none") output else w.default,
    }),
  }

  action userChoosesDefault = all {
    w.present != Set(),
    nondet output = w.present.oneOf()
    worldDoes({ ...w, default: output, untold: true }),
  }

  action outputRefuses = {
    nondet output = OUTPUTS.oneOf()
    nondet on = Set(true, false).oneOf()
    worldDoes({ ...w, refusing: if (on) w.refusing.union(Set(output)) else w.refusing.exclude(Set(output)) })
  }

  action windowsTells = all {
    w.untold,
    w' = { ...w, untold: false },
    coreDoes({ ...c, orders: [], lookIn: SETTLE }),
  }

  action captureBreaks = all {
    c.captured != "none",
    w' = w,
    c' = { ...c, orders: [] }.leave().look(w),
    leftWorking' = leftWorking,
    openedTwice' = openedTwice,
  }

  action timePasses = {
    nondet time = PASSING_TIMES.oneOf()
    all {
      not(c.broken),
      w' = w,
      coreDoes({ ...c, orders: [] }.pass(w, time)),
    }
  }

  action step = any {
    outputGoes,
    outputComes,
    userChoosesDefault,
    outputRefuses,
    windowsTells,
    captureBreaks,
    timePasses,
  }

  val quiet = not(w.untold) and c.lookIn < 0 and not(c.broken)

  val capturesTheWantedOutputWhenQuiet = quiet implies c.captured == w.wanted(c.saved)

  val saysWhenItFallsBack =
    c.captured != "none" implies (c.fallback iff c.saved != "" and c.captured != c.saved)

  val looksOnWhileNothingIsCaptured = c.captured == "none" implies c.lookIn >= 0

  val staysWhileItWorks = not(leftWorking)

  val opensOncePerLook = not(openedTwice)

  val safe = and {
    capturesTheWantedOutputWhenQuiet,
    saysWhenItFallsBack,
    looksOnWhileNothingIsCaptured,
    staysWhileItWorks,
    opensOncePerLook,
  }
}

module real {
  import outputs(SETTLE = 2, RETRY = 20, PASSING_TIMES = Set(1, 2, 20)).*
}

module short {
  import outputs(SETTLE = 1, RETRY = 2, PASSING_TIMES = Set(1)).*
}
