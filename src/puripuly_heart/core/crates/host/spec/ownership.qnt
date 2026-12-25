/// Who owns the settings, and whether anybody is still there to listen for.
///
/// Every core belongs to one window or, when headless, to nobody. Cores for the same settings
/// may start at any moment. The first to create the pipe owns the settings; a later one with a
/// window passes that window's words on to the owner. Cores, windows and connections may
/// disappear at any moment. One tick is three seconds.
///
/// `phase` is what an owner tells others. `ending` is how far its end has come: first it is only
/// "asked" for, then the core stops accepting newcomers, and only then it is "draining" its work,
/// which can take long.
module ownership {
  type Core = {
    attended: bool,
    mode: str,
    phase: str,
    ending: str,
    talk: bool,
    window: bool,
    link: int,
    late: bool,
    asked: bool,
    alone: int,
    left: bool,
  }

  type World = {
    cores: int -> Core,
    pipe: int,
    attending: Set[int],
  }

  pure val FIRST = 10
  pure val GRACE = 1
  pure val UNATTENDED = 10
  pure val WATCHED = -1

  pure val PARTING = Set("farewell", "windowVanishes", "relayBreaks")

  const LIMIT: int

  var w: World
  var last: { act: str, core: int, stopped: Set[int], silenced: Set[int], alone: Set[int] }

  pure def windowsOf(s: World, owner: int): Set[int] =
    s.attending.filter(id => id == owner or (s.cores.get(id).mode == "relay" and s.cores.get(id).link == owner))

  pure def revise(s: World, id: int, core: Core): World = { ...s, cores: s.cores.put(id, core) }

  /// Serves windows and has not been asked to end.
  pure def runs(core: Core): bool =
    core.mode == "owner" and core.phase == "serving" and core.ending == ""

  pure def stop(s: World, id: int): World = {
    val core = s.cores.get(id)
    if (runs(core))
      revise({ ...s, attending: s.attending.exclude(windowsOf(s, id)) }, id,
        { ...core, ending: "asked", talk: false, alone: WATCHED })
    else s
  }

  pure def parted(s: World, owner: int, kind: str): World = {
    val core = s.cores.get(owner)
    if (not(runs(core)) or windowsOf(s, owner) != Set()) s
    else if (kind == "lost") revise(s, owner, { ...core, alone: 0, left: true })
    else if (core.attended) stop(s, owner)
    else revise(s, owner, { ...core, talk: false, alone: WATCHED })
  }

  pure def leave(s: World, id: int, kind: str): World = {
    val core = s.cores.get(id)
    val owner = if (core.mode == "relay") core.link else id
    val rest = { ...s, attending: s.attending.exclude(Set(id)) }
    if (s.attending.contains(id)) parted(rest, owner, kind) else rest
  }

  pure def relayEnds(s: World, id: int): World = {
    val after = leave(s, id, "lost")
    revise(after, id, { ...after.cores.get(id), mode: "gone" })
  }

  pure def ownerEnds(s: World, id: int): World =
    revise({ ...s, pipe: 0, attending: s.attending.exclude(windowsOf(s, id)) }, id,
      { ...s.cores.get(id), mode: "gone", phase: "", ending: "", talk: false, alone: WATCHED })

  pure def tick(core: Core): Core =
    if (core.mode == "creating" or core.mode == "asking") { ...core, late: true }
    else if (not(runs(core)) or core.alone == WATCHED) core
    else {
      val alone = core.alone + 1
      if (not(core.left)) { ...core, alone: alone }
      else if (core.attended) { ...core, alone: alone, talk: core.talk and alone < GRACE }
      else if (alone >= GRACE) { ...core, alone: WATCHED, talk: false }
      else { ...core, alone: alone }
    }

  pure def tooLong(core: Core): bool =
    runs(core) and core.alone >= (if (core.left) GRACE + UNATTENDED else FIRST)

  pure def ids(s: World): Set[int] = s.cores.keys()

  pure def owners(s: World): Set[int] = ids(s).filter(id => s.cores.get(id).mode == "owner")

  action become(act: str, id: int, after: World): bool = all {
    w' = after,
    last' = {
      act: act,
      core: id,
      stopped: owners(w).filter(o =>
        w.cores.get(o).ending == "" and after.cores.get(o).ending == "asked"),
      silenced: owners(w).filter(o =>
        w.cores.get(o).talk and runs(after.cores.get(o)) and not(after.cores.get(o).talk)),
      alone: owners(w).filter(o =>
        windowsOf(w, o).exclude(if (PARTING.contains(act)) Set(id) else Set()) == Set()),
    },
  }

  action init = all {
    w' = { cores: Map(), pipe: 0, attending: Set() },
    last' = { act: "", core: 0, stopped: Set(), silenced: Set(), alone: Set() },
  }

  pure def fresh(attended: bool): Core = {
    attended: attended, mode: "creating", phase: "", ending: "", talk: false, window: attended,
    link: 0, late: false, asked: false, alone: WATCHED, left: false,
  }

  /// One core already serves, and a second window already found it.
  action alreadyShared = {
    nondet attended = Set(true, false).oneOf()
    all {
      w' = {
        cores: Map(
          1 -> { ...fresh(attended), mode: "owner", phase: "serving", alone: if (attended) 0 else WATCHED },
          2 -> { ...fresh(true), mode: "relay", link: 1 }
        ),
        pipe: 1,
        attending: Set(),
      },
      last' = { act: "", core: 0, stopped: Set(), silenced: Set(), alone: Set() },
    }
  }

  action coreStarts = {
    nondet attended = Set(true, false).oneOf()
    val id = ids(w).size() + 1
    all {
      id <= LIMIT,
      become("coreStarts", id, revise(w, id, fresh(attended))),
    }
  }

  action coreCreates = {
    nondet id = ids(w).filter(c => w.cores.get(c).mode == "creating").oneOf()
    val core = w.cores.get(id)
    become("coreCreates", id,
      if (w.pipe == 0) revise({ ...w, pipe: id }, id, { ...core, mode: "owner", phase: "starting" })
      else if (core.late) revise(w, id, { ...core, mode: if (core.attended) "busy" else "already" })
      else revise(w, id, { ...core, mode: "asking" }))
  }

  action coreAsks = {
    nondet id = ids(w).filter(c => w.cores.get(c).mode == "asking").oneOf()
    val core = w.cores.get(id)
    become("coreAsks", id,
      if (w.pipe == 0) revise(w, id, { ...core, mode: "creating" })
      else if (not(core.attended)) revise(w, id, { ...core, mode: "already" })
      else if (w.cores.get(w.pipe).phase != "serving") revise(w, id, { ...core, mode: "busy" })
      else if (not(core.window)) revise(w, id, { ...core, mode: "gone" })
      else revise(w, id, { ...core, mode: "relay", link: w.pipe }))
  }

  action coreIsReady = {
    nondet id = ids(w).filter(c => w.cores.get(c).phase == "starting").oneOf()
    val core = w.cores.get(id)
    val serving = revise(w, id, { ...core, phase: "serving", alone: if (core.attended) 0 else WATCHED })
    become("coreIsReady", id,
      if (core.asked or (core.attended and not(core.window))) stop(serving, id) else serving)
  }

  action settingsAreUnreadable = {
    nondet id = ids(w).filter(c => w.cores.get(c).phase == "starting").oneOf()
    become("settingsAreUnreadable", id, ownerEnds(w, id))
  }

  action windowSaysHello = {
    nondet id = ids(w).filter(c => {
      val core = w.cores.get(c)
      val owner = if (core.mode == "relay") core.link else c
      core.window and not(w.attending.contains(c)) and runs(w.cores.get(owner))
    }).oneOf()
    val core = w.cores.get(id)
    val owner = if (core.mode == "relay") core.link else id
    become("windowSaysHello", id,
      revise({ ...w, attending: w.attending.union(Set(id)) }, owner,
        { ...w.cores.get(owner), alone: WATCHED, left: true }))
  }

  action farewell = {
    nondet id = w.attending.oneOf()
    val after = leave(w, id, "farewell")
    val core = after.cores.get(id)
    become("farewell", id,
      revise(after, id, { ...core, window: false, mode: if (core.mode == "relay") "gone" else core.mode }))
  }

  action windowVanishes = {
    nondet id = ids(w).filter(c => w.cores.get(c).window).oneOf()
    val core = w.cores.get(id)
    val gone = revise(w, id, { ...core, window: false })
    val alone = { ...gone, attending: gone.attending.exclude(Set(id)) }
    become("windowVanishes", id,
      if (core.mode == "relay") relayEnds(gone, id)
      else if (core.mode == "owner" and windowsOf(alone, id) == Set()) stop(alone, id)
      else alone)
  }

  action relayBreaks = {
    nondet id = ids(w).filter(c => w.cores.get(c).mode == "relay").oneOf()
    become("relayBreaks", id, relayEnds(w, id))
  }

  action relayNoticesTheEnd = {
    nondet id = ids(w).filter(c =>
      w.cores.get(c).mode == "relay" and w.cores.get(w.cores.get(c).link).mode == "gone").oneOf()
    become("relayNoticesTheEnd", id, revise(w, id, { ...w.cores.get(id), mode: "gone" }))
  }

  action coreIsKilled = {
    nondet id = ids(w).filter(c => Set("creating", "asking", "owner").contains(w.cores.get(c).mode)).oneOf()
    become("coreIsKilled", id,
      if (w.pipe == id) ownerEnds(w, id) else revise(w, id, { ...w.cores.get(id), mode: "gone" }))
  }

  action windowsAsksToEnd = {
    nondet id = owners(w).filter(o => not(w.cores.get(o).attended)).oneOf()
    val asked = revise(w, id, { ...w.cores.get(id), asked: true })
    become("windowsAsksToEnd", id, stop(asked, id))
  }

  action coreStopsAccepting = {
    nondet id = owners(w).filter(o =>
      w.cores.get(o).ending == "asked" and w.cores.get(o).phase == "serving").oneOf()
    become("coreStopsAccepting", id, revise(w, id, { ...w.cores.get(id), phase: "closing" }))
  }

  action coreDrains = {
    nondet id = owners(w).filter(o =>
      w.cores.get(o).ending == "asked" and w.cores.get(o).phase == "closing").oneOf()
    become("coreDrains", id, revise(w, id, { ...w.cores.get(id), ending: "draining" }))
  }

  action coreFinishes = {
    nondet id = owners(w).filter(o => w.cores.get(o).ending == "draining").oneOf()
    become("coreFinishes", id, ownerEnds(w, id))
  }

  action userTalks = {
    nondet id = owners(w).filter(o => runs(w.cores.get(o)) and windowsOf(w, o) != Set()).oneOf()
    become("userTalks", id, revise(w, id, { ...w.cores.get(id), talk: true }))
  }

  action timePasses = {
    val passed = { ...w, cores: w.cores.keys().mapBy(id => tick(w.cores.get(id))) }
    become("timePasses", 0,
      owners(passed).filter(id => tooLong(passed.cores.get(id))).fold(passed, (s, id) => stop(s, id)))
  }

  action step = any {
    coreStarts, coreCreates, coreCreates, coreAsks, coreAsks, coreIsReady, coreIsReady,
    settingsAreUnreadable, windowSaysHello, windowSaysHello, farewell, windowVanishes,
    relayBreaks, relayNoticesTheEnd, coreIsKilled, windowsAsksToEnd,
    coreStopsAccepting, coreDrains, coreFinishes,
    userTalks, userTalks, timePasses, timePasses, timePasses,
  }

  /// Windows come and stay for a while, so that several of them share one core.
  action windowsStep = any {
    coreStarts, coreStarts, coreCreates, coreCreates, coreAsks, coreAsks, coreIsReady, coreIsReady,
    windowSaysHello, windowSaysHello, windowSaysHello, windowSaysHello, userTalks, userTalks,
    farewell, relayBreaks, windowVanishes, coreStopsAccepting, coreDrains, coreFinishes, timePasses,
  }

  /// Little happens, so that the long waits run out.
  action quietStep = any {
    windowSaysHello, relayBreaks, userTalks,
    timePasses, timePasses, timePasses, timePasses, timePasses, timePasses, timePasses,
    timePasses, timePasses, timePasses, timePasses, timePasses, timePasses, timePasses,
  }

  val oneOwner = owners(w).size() <= 1 and owners(w).forall(id => w.pipe == id)

  val talkNeedsAWindow = owners(w).forall(id => {
    val core = w.cores.get(id)
    core.talk implies (runs(core) and (windowsOf(w, id) != Set() or (core.alone >= 0 and core.alone < GRACE)))
  })

  val nobodyStopsUnderAWindow = and {
    last.stopped.forall(o => last.act == "windowsAsksToEnd" or last.alone.contains(o)),
    last.silenced.forall(o => last.alone.contains(o)),
  }

  val attendedCoresEnd = owners(w).forall(id => {
    val core = w.cores.get(id)
    (core.attended and runs(core) and windowsOf(w, id) == Set()) implies
      (core.alone >= 0 and core.alone < (if (core.left) GRACE + UNATTENDED else FIRST))
  })

  val headlessCoresStay = last.stopped.forall(o =>
    w.cores.get(o).attended or w.cores.get(o).asked)

  val relaysHaveTwoSides = ids(w).forall(id =>
    w.cores.get(id).mode == "relay" implies w.cores.get(id).window)

  val onlyLiveWindowsAttend = w.attending.forall(id => w.cores.get(id).window)

  val launchesEndAtALiveOwner = Set("coreAsks", "coreCreates").contains(last.act) implies {
    val core = w.cores.get(last.core)
    and {
      Set("busy", "already").contains(core.mode) implies w.pipe != 0,
      core.mode == "relay" implies w.cores.get(core.link).phase == "serving",
    }
  }

  val noWindowReachesADrainingCore = last.act == "coreAsks" implies {
    val core = w.cores.get(last.core)
    core.mode == "relay" implies w.cores.get(core.link).ending != "draining"
  }

  val rules = and {
    oneOwner, talkNeedsAWindow, nobodyStopsUnderAWindow, attendedCoresEnd, headlessCoresStay,
    relaysHaveTwoSides, onlyLiveWindowsAttend, launchesEndAtALiveOwner,
    noWindowReachesADrainingCore,
  }

  val aRelayWorks = ids(w).exists(id => w.cores.get(id).mode == "relay" and w.attending.contains(id))
  val aNewOwnerAfterTheOld = owners(w).exists(id =>
    ids(w).exists(o => o < id and w.cores.get(o).mode == "gone") and w.cores.get(id).phase == "serving")
  val talkSurvivesAShortLoss = last.act == "windowSaysHello" and owners(w).exists(id => w.cores.get(id).talk)
  val aHeadlessCoreFallsSilent = last.silenced.exists(id => not(w.cores.get(id).attended))
  val aWindowIsToldBusy = ids(w).exists(id => w.cores.get(id).mode == "busy")
  val aWindowIsToldBusyByADrainingCore = last.act == "coreAsks" and w.pipe != 0
    and w.cores.get(last.core).mode == "busy" and w.cores.get(w.pipe).ending == "draining"
  val aWindowArrivesJustBeforeTheEnd = last.act == "coreAsks"
    and w.cores.get(last.core).mode == "relay" and w.cores.get(w.pipe).ending == "asked"
  val anotherWindowKeepsTheCore = last.act == "windowVanishes" and w.pipe == last.core and w.pipe != 0
    and runs(w.cores.get(w.pipe))
  val nobodyCameBack = last.act == "timePasses" and last.stopped.exists(id => w.cores.get(id).left)
  val nobodyEverCame = last.act == "timePasses" and last.stopped.exists(id => not(w.cores.get(id).left))
}

module four { import ownership(LIMIT = 4).* }
module three { import ownership(LIMIT = 3).* }
module two { import ownership(LIMIT = 2).* }
