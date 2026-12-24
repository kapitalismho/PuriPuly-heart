module gemma {
  const START: int
  const STOP: int
  const LINGER: int
  const LOOK_AGAIN: int
  const FIND_WORK: int
  const LEAVE: int
  const SETTLE_AGAIN: int
  const SETTLE: int
  const JOBS: int
  const PASSING_TIMES: Set[int]

  type Job = { who: int, id: int, model: int }

  type Slot = {
    doing: str,
    who: int,
    id: int,
    next: str,
    holds: int,
    used: int,
    until: int,
    look: int,
  }

  type Core = {
    phase: str,
    left: int,
    route: str,
    after: str,
    leaving: str,
    model: int,
    loading: int,
    wanted: int,
    wantedModel: int,
    pending: bool,
    failed: bool,
    vacating: Set[int],
    queue: List[Job],
    slots: int -> Slot,
    uses: int,
    unused: int,
    told: Set[(str, int)],
  }

  type Seen = { phase: str, wakes: int, preparing: bool, serves: bool, owed: Set[int], told: Set[(str, int)] }

  pure val CHANNELS = Set(0, 1)
  pure val SLOTS = Set(0, 1, 2)
  pure val SMALL = 0
  pure val LARGE = 1
  pure val EMPTY: Slot = { doing: "free", who: -1, id: -1, next: "", holds: -1, used: 0, until: -1, look: -1 }
  pure val WAITS = Set("restoring", "priming", "saving", "templating", "answering", "withdrawn")

  var c: Core
  var seen: Seen
  var numbered: int
  var chosen: int
  var loads: Set[int]

  var lives: bool
  var works: int -> str
  var looks: Set[int]
  var twoServers: bool
  var overlap: bool
  var tooMany: bool

  pure def tell(s: Core, what: str, whom: int): Core = { ...s, told: s.told.union(Set((what, whom))) }
  pure def withSlot(s: Core, at: int, slot: Slot): Core = { ...s, slots: s.slots.set(at, slot) }
  pure def free(slot: Slot): Slot = { ...slot, doing: "free", who: -1, id: -1, next: "", until: -1, look: -1 }
  pure def eachSlot(s: Core, change: (Core, int) => Core): Core = s.change(0).change(1).change(2)

  pure def hasJob(slot: Slot): bool = Set("templating", "answering").contains(slot.doing)
  pure def isBusy(slot: Slot): bool = not(Set("free", "lost").contains(slot.doing))
  pure def warms(slot: Slot): int =
    if (Set("restoring", "priming", "saving").contains(slot.doing)
      or slot.doing == "settling" and slot.next != "free") slot.who
    else -1

  pure def owedOf(s: Core): Set[Job] = {
    val queued = s.queue.foldl(Set(), (jobs, job) => jobs.union(Set(job)))
    val running = SLOTS.filter(at => s.slots.get(at).hasJob())
      .map(at => { who: s.slots.get(at).who, id: s.slots.get(at).id, model: s.model })
    queued.union(running)
  }

  pure def refuse(s: Core): Core =
    { ...s.queue.foldl(s, (t, job) => t.tell("failed", job.id)), queue: [] }
  pure def failRunning(s: Core): Core = {
    val answered = s.eachSlot((t, at) =>
      if (t.slots.get(at).hasJob()) t.tell("failed", t.slots.get(at).id) else t)
    { ...answered, slots: SLOTS.mapBy(_ => EMPTY), uses: 0 }
  }
  pure def disappoint(s: Core): Core = {
    val refused = s.refuse()
    if (s.pending) { ...refused.tell("not prepared", -1), pending: false, failed: true } else refused
  }

  pure def start(s: Core, route: str): Core =
    { ...s.tell("start", if (route == "cpu") 0 else 1), phase: "starting", left: START, route: route }
  pure def kill(s: Core, after: str): Core = {
    ...s.tell("kill", -1),
    phase: "stopping", left: STOP, after: after, leaving: "",
    slots: SLOTS.mapBy(_ => EMPTY), uses: 0,
  }
  pure def off(s: Core): Core = { ...s, phase: "off", left: -1, after: "", leaving: "" }
  pure def fallBack(s: Core): Core =
    if (s.route == "vulkan" and s.model == SMALL) s.off().start("cpu") else s.off().disappoint()

  pure def dropWork(s: Core, partial: str): Core = {
    val told = if (s.loading >= 0) s.tell(partial, s.loading) else s
    { ...told.tell("drop work", -1).off(), loading: -1 }
  }

  pure def abandon(s: Core, partial: str): Core =
    if (s.phase == "model" or s.phase == "gpu") s.dropWork(partial)
    else if (s.phase == "starting") s.kill("")
    else if (s.phase == "up") s.failRunning().kill("")
    else if (s.phase == "stopping") { ...s, after: "" }
    else s

  pure def release(s: Core, partial: str): Core = {
    val refused = s.disappoint()
    { ...refused, wanted: -1, failed: false }.abandon(partial)
  }

  pure def doubt(s: Core, at: int): Core = {
    val slot = s.slots.get(at)
    val leaving = if (slot.warms() >= 0) "fall" else if (s.leaving == "") "plain" else s.leaving
    { ...s.withSlot(at, { ...slot, doing: "lost", until: -1, look: -1, next: "" }), leaving: leaving }
  }

  pure def post(s: Core, at: int, doing: str): Core =
    s.withSlot(at, { ...s.slots.get(at), doing: doing, next: "", until: -1, look: -1 }).tell(doing, at)
  pure def watch(s: Core, at: int, doing: str, limit: int, follows: str): Core =
    s.withSlot(at, { ...s.slots.get(at), doing: doing, next: follows, until: limit, look: -1 }).tell("look", at)
  pure def forget(s: Core, at: int): Core = s.withSlot(at, { ...s.slots.get(at), holds: -1 })
  pure def rest(s: Core, at: int): Core = s.withSlot(at, s.slots.get(at).free())
  pure def warmed(s: Core, at: int): Core =
    s.withSlot(at, { ...s.slots.get(at).free(), holds: s.slots.get(at).who })

  pure def hear(s: Core, at: int, how: str): Core = {
    val slot = s.slots.get(at)
    if (slot.doing == "restoring") {
      if (how == "done") s.warmed(at)
      else if (how == "lost") s.watch(at, "settling", SETTLE, "prime")
      else s.post(at, "priming")
    }
    else if (slot.doing == "priming") {
      if (how == "done") s.post(at, "saving") else s.doubt(at)
    }
    else if (slot.doing == "saving") {
      if (how == "lost") s.watch(at, "settling", SETTLE, "keep") else s.warmed(at)
    }
    else if (slot.doing == "templating") {
      if (how == "done") s.post(at, "answering") else s.tell("failed", slot.id).rest(at)
    }
    else {
      val told = if (slot.doing == "withdrawn") s.tell("hang up", at)
        else s.tell(if (how == "done") "answered" else "failed", slot.id)
      if (how == "done") told.rest(at)
      else if (how == "refused") told.forget(at).watch(at, "settling", SETTLE, "free")
      else told.doubt(at)
    }
  }

  pure def again(s: Core, at: int, wait: int): Core = s.withSlot(at, { ...s.slots.get(at), look: wait })

  pure def see(s: Core, at: int, view: str): Core = {
    val slot = s.slots.get(at)
    if (slot.doing == "withdrawn") {
      if (slot.until < 0) s
      else if (view == "busy") s.tell("hang up", at).watch(at, "leaving", LEAVE, "")
      else if (view == "idle") s.again(at, LOOK_AGAIN)
      else s.withSlot(at, { ...slot, until: -1, look: -1 })
    }
    else if (not(Set("leaving", "settling").contains(slot.doing))) s
    else if (view == "nothing") s.doubt(at)
    else if (slot.doing == "leaving") (if (view == "busy") s.again(at, LOOK_AGAIN) else s.rest(at))
    else if (view == "busy") s.again(at, SETTLE_AGAIN)
    else if (slot.next == "prime") s.post(at, "priming")
    else if (slot.next == "keep") s.warmed(at)
    else s.rest(at)
  }

  pure def tick(s: Core, at: int): Core = {
    val slot = s.slots.get(at)
    if (slot.until == 0) {
      if (slot.doing == "withdrawn") s.withSlot(at, { ...slot, until: -1, look: -1 }) else s.doubt(at)
    }
    else if (slot.look == 0) s.withSlot(at, { ...slot, look: -1 }).tell("look", at)
    else s
  }

  pure def isFull(s: Core): bool =
    SLOTS.filter(at => s.slots.get(at).isBusy()).size() >= (if (s.route == "cpu") 1 else 2)

  pure def pick(s: Core, who: int): int = {
    val rank = SLOTS.mapBy(at => {
      val slot = s.slots.get(at)
      val fits = who >= 0 and slot.holds == who
      (if (slot.doing == "free") 0 else 1000000) + (if (fits) 0 else 100000)
        + (if (slot.holds >= 0) 10000 else 0) + (if (slot.holds >= 0 and not(fits)) slot.used * 10 else 0) + at
    })
    SLOTS.fold(0, (best, at) => if (rank.get(at) < rank.get(best)) at else best)
  }
  pure def take(s: Core, at: int): Core =
    { ...s.withSlot(at, { ...s.slots.get(at), used: s.uses + 1 }), uses: s.uses + 1 }
  pure def warm(s: Core, at: int, who: int): Core =
    s.withSlot(at, { ...s.slots.get(at), who: who, holds: -1 }).post(at, "restoring")

  pure def prepare(s: Core): Core =
    if (not(s.pending)) s
    else if (SLOTS.exists(at => s.slots.get(at).holds == s.wanted)) { ...s.tell("prepared", -1), pending: false }
    else if (SLOTS.exists(at => s.slots.get(at).warms() == s.wanted) or s.isFull()) s
    else s.take(s.pick(-1)).warm(s.pick(-1), s.wanted)

  pure def handOut(s: Core): Core = {
    val begun = s.prepare()
    val blocked = begun.pending and not(SLOTS.exists(at => begun.slots.get(at).warms() == begun.wanted))
    if (blocked) begun
    else {
      val done = begun.queue.foldl({ s: { ...begun, queue: [] }, taken: Set(), full: false }, (t, job) => {
        val kept = { ...t.s, queue: t.s.queue.append(job) }
        val ready = SLOTS.exists(at => t.s.slots.get(at).doing == "free" and t.s.slots.get(at).holds == job.who)
        val warming = SLOTS.filter(at => not(ready) and not(t.taken.contains(at)) and t.s.slots.get(at).warms() == job.who)
        if (t.full) { ...t, s: kept }
        else if (warming != Set())
          { ...t, s: kept, taken: t.taken.union(Set(warming.fold(9, (least, at) => if (at < least) at else least))) }
        else if (t.s.isFull()) { ...t, s: kept, full: true }
        else {
          val at = t.s.pick(job.who)
          if (t.s.slots.get(at).holds == job.who) {
            val given = t.s.take(at)
            { ...t, s: given.withSlot(at, { ...given.slots.get(at), who: job.who, id: job.id }).post(at, "templating") }
          }
          else { ...t, s: kept.take(at).warm(at, job.who), taken: t.taken.union(Set(at)) }
        }
      })
      done.s
    }
  }

  pure def linger(s: Core): Core = {
    val used = s.wanted >= 0 or s.queue.length() > 0 or SLOTS.exists(at => s.slots.get(at).hasJob())
    if (used or s.phase != "up") { ...s, unused: -1 }
    else if (s.unused < 0) { ...s, unused: LINGER }
    else if (s.unused == 0) { ...s, unused: -1 }.kill("")
    else s
  }

  pure def target(s: Core): int =
    if (s.wanted >= 0) s.wantedModel
    else s.queue.foldl({ id: -1, model: -1 }, (newest, job) =>
      if (job.id > newest.id) { id: job.id, model: job.model } else newest).model

  pure def begin(s: Core, model: int): Core =
    if (s.phase == "off" and (s.pending or s.queue.length() > 0))
      { ...s.tell("fetch", model), phase: "model", model: model, loading: if (s.pending) model else -1 }
    else s

  pure def turnAway(s: Core): Core = {
    val leaves = s.vacating.filter(model => not(s.needs(model)))
    val told = s.queue.foldl(s, (t, job) => if (leaves.contains(job.model)) t.tell("failed", job.id) else t)
    { ...told, queue: s.queue.select(job => not(leaves.contains(job.model))) }
  }

  pure def settle(asked: Core): Core = {
    val before = asked.turnAway()
    val aim = before.target()
    val stale = before.queue.select(job => job.model != aim)
    val s = {
      ...stale.foldl(before, (t, job) => t.tell("failed", job.id)),
      queue: before.queue.select(job => job.model == aim),
    }
    val moved =
      if (s.phase == "off") s.begin(aim)
      else if (Set("model", "gpu", "starting").contains(s.phase) and aim != s.model) s.abandon("keep").begin(aim)
      else if (s.phase == "stuck") s.disappoint()
      else if (s.phase == "up" and aim >= 0 and aim != s.model) s.abandon("keep")
      else if (s.phase == "up" and s.leaving != "") {
        if (SLOTS.exists(at => s.slots.get(at).isBusy())) s
        else s.kill(if (s.leaving == "fall") "fall" else "")
      }
      else if (s.phase == "up") s.handOut()
      else s
    moved.linger().vacate()
  }

  pure def needs(s: Core, model: int): bool = s.wanted >= 0 and not(s.failed) and s.wantedModel == model
  pure def vacate(s: Core): Core = Set(SMALL, LARGE).fold(s, (t, model) => {
    val uses = t.phase != "off" and t.model == model
    val rest = { ...t, vacating: t.vacating.exclude(Set(model)) }
    if (not(t.vacating.contains(model))) t
    else if (t.needs(model) or uses and t.phase == "stuck") rest.tell("in use", model)
    else if (uses) t
    else rest.tell("free", model)
  })

  pure def least(times: Set[int]): int =
    times.filter(time => time >= 0).fold(-1, (best, time) => if (best < 0 or time < best) time else best)
  pure def nextAlarm(s: Core): int =
    SLOTS.map(at => least(Set(s.slots.get(at).until, s.slots.get(at).look)))
      .union(Set(s.left, s.unused)).least()

  pure def sooner(left: int, time: int): int = if (left < 0) left else left - time
  pure def pass(s: Core, time: int): Core = {
    {
      ...s,
      left: sooner(s.left, time),
      unused: sooner(s.unused, time),
      slots: SLOTS.mapBy(at => { ...s.slots.get(at), until: sooner(s.slots.get(at).until, time), look: sooner(s.slots.get(at).look, time) }),
    }
  }

  pure def alarm(s: Core): Core = {
    val phased =
      if (s.left == 0 and s.phase == "starting") s.kill("fall")
      else if (s.left == 0 and s.phase == "stopping") { ...s, phase: "stuck", left: -1, after: "" }
      else s
    phased.eachSlot((t, at) => t.tick(at))
  }

  pure def gone(s: Core): Core =
    if (s.phase == "starting") s.fallBack()
    else if (s.phase == "up") {
      val warming = s.leaving == "fall" or SLOTS.exists(at => s.slots.get(at).warms() >= 0)
      if (warming) s.failRunning().fallBack() else s.failRunning().off()
    }
    else if (s.after == "fall") s.fallBack()
    else s.off()

  pure def look(s: Core): Seen = {
    phase: if (s.phase == "stuck") "stopping" else s.phase,
    wakes: s.nextAlarm(),
    preparing: s.pending,
    serves: s.phase == "up" and s.leaving == "",
    owed: s.owedOf().map(job => job.id),
    told: s.told,
  }

  pure def says(s: Core, what: str): bool = s.told.exists(word => word._1 == what)
  pure def posts(s: Core, at: int): bool =
    Set("restoring", "priming", "saving", "answering").exists(what => s.told.contains((what, at)))
  pure def quiet(s: Core): Core = { ...s, told: Set() }

  action happens(after: Core, server: bool, work: int -> str, eyes: Set[int]): bool = {
    val shown = after.settle()
    val ended = shown.says("kill") or not(server)
    all {
      c' = shown,
      seen' = shown.look(),
      lives' = (server or shown.says("start")),
      loads' = {
        val kept = loads.filter(model => shown.phase == "model"
          and not(shown.told.contains(("keep", model))) and not(shown.told.contains(("discard", model))))
        kept.union(shown.told.filter(word => word._1 == "fetch" and shown.pending).map(word => word._2))
      },
      works' = SLOTS.mapBy(at =>
        if (ended) "none" else if (shown.posts(at)) "queued" else work.get(at)),
      looks' = if (ended) Set() else {
        val kept = eyes.filter(at => not(shown.told.contains(("hang up", at))))
        kept.union(SLOTS.filter(at => shown.told.contains(("look", at))))
      },
      twoServers' = (twoServers or server and shown.says("start")),
      overlap' = (overlap or SLOTS.exists(at => shown.posts(at) and work.get(at) != "none")),
      tooMany' = (tooMany or not(ended) and
        SLOTS.filter(at => shown.posts(at) or work.get(at) != "none").size() > (if (shown.route == "cpu") 1 else 2)),
    }
  }

  action event(after: Core): bool = all { chosen' = chosen, numbered' = numbered, happens(after, lives, works, looks) }

  action init = all {
    c' = {
      phase: "off", left: -1, route: "vulkan", after: "", leaving: "", model: -1, loading: -1,
      wanted: -1, wantedModel: -1, pending: false, failed: false, vacating: Set(),
      queue: [], slots: SLOTS.mapBy(_ => EMPTY), uses: 0, unused: -1, told: Set(),
    },
    seen' = { phase: "off", wakes: -1, preparing: false, serves: false, owed: Set(), told: Set() },
    numbered' = 0,
    chosen' = SMALL,
    loads' = Set(),
    lives' = false,
    works' = SLOTS.mapBy(_ => "none"),
    looks' = Set(),
    twoServers' = false,
    overlap' = false,
    tooMany' = false,
  }

  action userPrepares = {
    nondet who = CHANNELS.oneOf()
    nondet model = Set(SMALL, LARGE).oneOf()
    val same = c.wanted == who and c.wantedModel == model
    val replaced = if (c.pending and not(same)) c.quiet().tell("superseded", -1) else c.quiet()
    val withoutDownload = Set("model", "gpu").contains(c.phase) and not(c.pending)
    val begun = if (withoutDownload) replaced.dropWork("keep") else replaced
    all {
      chosen' = model,
      numbered' = numbered,
      happens({ ...begun, wanted: who, wantedModel: model, pending: true, failed: false }, lives, works, looks),
    }
  }

  action userStops = {
    nondet waits = Set(true, false).oneOf()
    val released = if (not(waits) or c.pending) c.quiet().release("keep") else c.quiet()
    all { c.wanted >= 0, event({ ...released, wanted: -1, failed: false }) }
  }

  action userCancels = all { c.pending, event(c.quiet().release("discard")) }

  action userDeletes = {
    nondet model = Set(SMALL, LARGE).oneOf()
    val unneeded = c.phase != "off" and c.model == model and (c.wanted < 0 or c.failed)
    val left = if (unneeded) c.quiet().abandon("keep") else c.quiet()
    all { not(c.vacating.contains(model)), event({ ...left, vacating: left.vacating.union(Set(model)) }) }
  }

  action sentenceEnds = {
    nondet who = CHANNELS.oneOf()
    all {
      c.owedOf().filter(job => job.who == who).size() < JOBS,
      numbered' = numbered + 1,
      chosen' = chosen,
      happens({ ...c.quiet(), queue: c.queue.append({ who: who, id: numbered, model: chosen }) }, lives, works, looks),
    }
  }

  action requestIsDropped = all {
    c.owedOf() != Set(),
    nondet id = c.owedOf().map(job => job.id).oneOf()
    val left = { ...c.quiet(), queue: c.queue.select(job => job.id != id) }
    event(left.eachSlot((t, at) => {
      val slot = t.slots.get(at)
      if (not(slot.hasJob()) or slot.id != id) t
      else if (slot.doing == "templating") t.tell("hang up", at).rest(at)
      else t.watch(at, "withdrawn", FIND_WORK, "")
    })),
  }

  action filesCome = {
    nondet good = Set(true, false).oneOf()
    all {
      Set("model", "gpu").contains(c.phase),
      event(
        if (not(good)) c.quiet().off().disappoint()
        else if (c.phase == "model") { ...c.quiet().tell("examine", -1), phase: "gpu", loading: -1 }
        else c.quiet().start("vulkan")),
    }
  }

  action serverStarts = all { c.phase == "starting", event({ ...c.quiet(), phase: "up", left: -1 }) }

  action serverDies = all {
    lives,
    chosen' = chosen,
    numbered' = numbered,
    happens(c.quiet().gone(), false, works, looks),
  }

  action serverTakes = {
    nondet at = SLOTS.oneOf()
    all {
      works.get(at) == "queued",
      chosen' = chosen,
      numbered' = numbered,
      happens(c.quiet(), lives, works.set(at, "running"), looks),
    }
  }

  action answers(at: int, how: str): bool = {
    val doing = c.slots.get(at).doing
    all {
      WAITS.contains(doing),
      chosen' = chosen,
      numbered' = numbered,
      happens(
        c.quiet().hear(at, how), lives,
        works.set(at, if (how == "lost" and doing != "templating") "running" else "none"), looks),
    }
  }

  action serverAnswers = {
    nondet at = SLOTS.oneOf()
    nondet how = Set("done", "refused", "lost").oneOf()
    at.answers(how)
  }

  action serverWorks = {
    nondet at = SLOTS.oneOf()
    at.answers("done")
  }

  action answerIsRefused = {
    nondet at = SLOTS.oneOf()
    all { c.slots.get(at).doing == "answering", at.answers("refused") }
  }

  action serverLeaves = {
    nondet at = SLOTS.oneOf()
    all {
      works.get(at) == "running",
      not(WAITS.contains(c.slots.get(at).doing)),
      chosen' = chosen,
      numbered' = numbered,
      happens(c.quiet(), lives, works.set(at, "none"), looks),
    }
  }

  pure def truth(work: str): str = if (work == "running") "busy" else "idle"

  action shows(at: int, view: str): bool = all {
      looks.contains(at),
      chosen' = chosen,
      numbered' = numbered,
      happens(c.quiet().see(at, view), lives, works, looks.exclude(Set(at))),
  }

  action serverShows = {
    nondet at = SLOTS.oneOf()
    nondet view = Set(works.get(at).truth(), "nothing").oneOf()
    at.shows(view)
  }

  action serverShowsWell = {
    nondet at = SLOTS.oneOf()
    nondet view = Set(works.get(at).truth()).oneOf()
    at.shows(view)
  }

  action timePasses = all {
    nondet most = PASSING_TIMES.oneOf()
    val alarm_ = c.nextAlarm()
    val time = if (alarm_ >= 0 and alarm_ < most) alarm_ else most
    event(c.quiet().pass(time).alarm()),
  }

  action step = any {
    userPrepares, userStops, userCancels, userDeletes, sentenceEnds, requestIsDropped, filesCome, serverStarts, serverDies,
    serverTakes, serverAnswers, serverLeaves, serverShows, timePasses,
  }

  action busyStep = any {
    sentenceEnds, sentenceEnds, requestIsDropped, serverTakes, serverTakes, serverWorks, serverWorks, answerIsRefused, serverLeaves,
    serverShowsWell, timePasses,
    all { Set("model", "gpu").contains(c.phase), filesCome },
    all { c.phase == "starting", serverStarts },
    all { c.phase == "stopping", serverDies },
  }

  val oneServer = not(twoServers)
  val slotsAreAlone = not(overlap)
  val notTooMany = not(tooMany)
  val requestsWaitForSomething = c.owedOf() != Set() or c.pending implies
    Set("model", "gpu", "starting", "up", "stopping").contains(c.phase)
  val servedFromItsPrefix = SLOTS.forall(at =>
    c.slots.get(at).hasJob() implies c.slots.get(at).holds == c.slots.get(at).who)
  val unusedEnds = and {
    c.phase == "up", c.wanted < 0, c.owedOf() == Set(),
  } implies c.unused >= 0
  val offIsOff = c.phase == "off" implies not(lives)
  val aFreeSlotIsUsed = and {
    c.phase == "up", c.leaving == "", not(c.pending), c.queue.length() > 0,
  } implies SLOTS.exists(at => c.slots.get(at).isBusy())
  val aReadySlotIsUsed = and {
    c.phase == "up", c.leaving == "", not(c.pending), not(c.isFull()),
  } implies c.queue.select(job =>
    SLOTS.exists(at => c.slots.get(at).doing == "free" and c.slots.get(at).holds == job.who)).length() == 0
  val onlyTheWantedLoads = loads.forall(model => c.phase == "model" and model == c.model and c.wanted >= 0)
  val oneModelIsAsked = c.owedOf().forall(job => job.model == c.target() or c.wanted < 0 and job.model == c.model)
  val aDeleteWaitsOnlyForTheEnd = c.vacating.forall(model => c.model == model and Set("model", "gpu", "starting", "stopping").contains(c.phase))
  val freedAfterTheEnd = Set(SMALL, LARGE).forall(model =>
    c.told.contains(("free", model)) implies c.phase == "off" or c.model != model)
  val doubtEnds = c.leaving != "" implies SLOTS.exists(at => c.slots.get(at).isBusy())

  val safe = and {
    oneServer, slotsAreAlone, notTooMany, requestsWaitForSomething, servedFromItsPrefix, unusedEnds, offIsOff,
    aFreeSlotIsUsed, aReadySlotIsUsed, onlyTheWantedLoads, oneModelIsAsked, doubtEnds,
    aDeleteWaitsOnlyForTheEnd, freedAfterTheEnd,
  }

  val answersTwo = SLOTS.filter(at => c.slots.get(at).doing == "answering").size() == 2
  val leavesASlot = SLOTS.exists(at => c.slots.get(at).doing == "leaving")
  val settlesASlot = SLOTS.exists(at => c.slots.get(at).doing == "settling")
  val fellBack = c.phase == "up" and c.route == "cpu"
  val drains = c.phase == "up" and c.leaving != ""
  val loadsAgain = c.told.exists(word => word._1 == "keep") and c.told.exists(word => word._1 == "fetch")
  val goesOnWithTheOther = c.told.exists(word => word._1 == "free") and c.told.exists(word => word._1 == "fetch")
  val getsStuck = c.phase == "stuck"
}

module real {
  import gemma(
    START = 120000, STOP = 10000, LINGER = 10000, LOOK_AGAIN = 25, FIND_WORK = 250, LEAVE = 2500,
    SETTLE_AGAIN = 100, SETTLE = 120000, JOBS = 2, PASSING_TIMES = Set(5, 25, 250, 10000, 120000)
  ).*
}

module orders {
  type Seen = { wanted: str }

  pure val ORDERS = Set("small", "large", "cancel", "call off", "stop", "leave")

  var given: List[str]
  var seen: Seen

  pure def asks(order: str): str = if (Set("small", "large").contains(order)) order else "nothing"

  action init = all { given' = [], seen' = { wanted: "nothing" } }

  action userOrders = {
    nondet order = ORDERS.oneOf()
    all { given.length() < 5, given' = given.append(order), seen' = seen }
  }

  action everybodyListens = all {
    given.length() > 0,
    given' = [],
    seen' = given.foldl(seen, (_, order) => { wanted: order.asks() }),
  }

  action step = any { userOrders, userOrders, everybodyListens }
}
