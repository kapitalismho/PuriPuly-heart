module qwen {
  const REUSE: int
  const START: int
  const SEGMENTS: int
  const PASSING_TIMES: Set[int]

  pure val CONNECTIONS = 2
  pure val NOWHERE = 0

  type Line = { id: int, link: str, rests: int }
  type Task = { segment: int, line: int, stage: str, waits: int, ended: bool, said: bool }
  type Order = { what: str, line: int, segment: int }

  type Core = {
    life: str,
    lines: List[Line],
    tasks: List[Task],
    dialled: int,
    begun: int,
    speaking: bool,
    broken: bool,
    dropped: bool,
    orders: List[Order],
  }

  var c: Core
  var closed: List[int]
  var asked: Set[int]
  var losses: int
  var oldLineAsked: bool

  pure def order(s: Core, what: str, line: int, segment: int): Core =
    { ...s, orders: s.orders.append({ what: what, line: line, segment: segment }) }

  pure def line(s: Core, id: int): Line =
    s.lines.foldl({ id: NOWHERE, link: "gone", rests: -1 }, (found, l) => if (l.id == id) l else found)

  pure def setLine(s: Core, new: Line): Core =
    { ...s, lines: s.lines.foldl([], (so, l) => so.append(if (l.id == new.id) new else l)) }

  pure def taskOn(s: Core, id: int): Task =
    s.tasks.foldl({ segment: 0, line: NOWHERE, stage: "none", waits: -1, ended: false, said: false },
      (found, t) => if (t.line == id) t else found)

  pure def setTask(s: Core, new: Task): Core =
    { ...s, tasks: s.tasks.foldl([], (so, t) => so.append(if (t.segment == new.segment) new else t)) }

  pure def dropTask(s: Core, segment: int): Core = { ...s, tasks: s.tasks.select(t => t.segment != segment) }

  pure def accepts(s: Core): bool = s.life == "opening" or s.life == "serving"

  pure def dial(s: Core): Core = {
    val id = s.dialled + 1
    { ...s.order("dial", id, 0), dialled: id, lines: s.lines.append({ id: id, link: "connecting", rests: -1 }) }
  }

  pure def hangUp(s: Core, id: int): Core = {
    val l = s.line(id)
    if (l.link == "connecting" or l.link == "open")
      s.setLine({ ...l, link: "leaving", rests: -1 }).order("hang up", id, 0)
    else s
  }

  pure def giveUp(s: Core, t: Task): Core = {
    val told = if (t.stage == "running" or t.stage == "finishing")
      s.order(if (t.said) "partial" else "failed", 0, t.segment) else s
    val leaving = if (s.accepts()) told.order("retiring", 0, 0) else told
    val gone = leaving.dropTask(t.segment)
    { ...gone, life: if (s.life == "left") "left" else "leaving", broken: true, tasks: gone.tasks.select(other => other.line != NOWHERE) }
      .hangUp(t.line)
  }

  pure def endTask(s: Core, t: Task): Core =
    if (t.stage == "silent") s.dropTask(t.segment).order("empty", 0, t.segment)
    else if (t.stage == "starting") s.setTask({ ...t, ended: true })
    else if (t.stage == "running") s.setTask({ ...t, stage: "finishing" }).order("finish", t.line, 0)
    else s

  pure def expire(s: Core): Core = {
    val rested = s.lines.foldl(s, (now, l) =>
      if (l.rests >= REUSE) now.setLine({ ...l, link: "leaving", rests: -1 }).order("hang up", l.id, 0) else now)
    rested.tasks.foldl(rested, (now, t) => if (t.waits >= START and now.tasks.indices().exists(i => now.tasks[i].segment == t.segment)) now.giveUp(t) else now)
  }

  pure def giveLines(s: Core): Core =
    s.tasks.foldl(s, (now, t) =>
      if (t.line != NOWHERE or t.stage != "starting") now
      else {
        val best = now.lines.foldl({ id: NOWHERE, link: "", rests: -1 }, (found, l) =>
          if (l.rests >= 0 and (found.id == NOWHERE or l.rests <= found.rests)) l else found)
        if (best.id != NOWHERE)
          now.setLine({ ...best, rests: -1 }).setTask({ ...t, line: best.id }).order("ask", best.id, 0)
        else now.setTask({ ...t, line: now.dialled + 1 }).dial()
      })

  pure def settle(s: Core): Core =
    if (s.life != "leaving" or s.tasks.length() > 0) s
    else {
      val told = if (s.broken) { ...s.order("lost", 0, 0), broken: false } else s
      val hung = told.lines.foldl(told, (now, l) => now.hangUp(l.id))
      if (hung.lines.length() == 0) { ...hung.order("end", 0, 0), life: "left" } else hung
    }

  pure def count(orders: List[Order], what: str): int = orders.select(o => o.what == what).length()

  action happens(after: Core): bool = {
    val s = after.giveLines().settle()
    all {
      c' = s,
      closed' = s.orders.foldl(closed, (so, o) =>
        if (Set("final", "empty", "partial", "failed").contains(o.what)) so.append(o.segment) else so),
      asked' = s.tasks.foldl(asked, (so, t) => if (s.line(t.line).link == "open") so.union(Set(t.segment)) else so),
      losses' = losses + s.orders.count("lost"),
      oldLineAsked' = (oldLineAsked or s.orders.indices().exists(i => s.orders[i].what == "ask" and c.line(s.orders[i].line).rests >= REUSE)),
    }
  }

  pure def quiet(s: Core): Core = { ...s, orders: [] }

  action init = all {
    c' = { life: "opening", lines: [], tasks: [], dialled: 0, begun: 0, speaking: false, broken: false, dropped: false, orders: [] }.dial().quiet(),
    closed' = [],
    asked' = Set(),
    losses' = 0,
    oldLineAsked' = false,
  }

  action segmentBegins = all {
    c.life == "serving", not(c.speaking), c.begun < SEGMENTS, c.tasks.length() < CONNECTIONS,
    happens({
      ...c.quiet(), begun: c.begun + 1, speaking: true,
      tasks: c.tasks.append({ segment: c.begun + 1, line: NOWHERE, stage: "silent", waits: -1, ended: false, said: false }),
    }),
  }

  pure def spoken(s: Core): Task =
    s.tasks.foldl({ segment: 0, line: NOWHERE, stage: "none", waits: -1, ended: false, said: false },
      (found, t) => if (t.segment == s.begun) t else found)

  action soundComes = all {
    c.speaking, not(c.dropped),
    happens(if (c.spoken().stage == "silent") c.quiet().setTask({ ...c.spoken(), stage: "starting", waits: 0 }) else c.quiet()),
  }

  action segmentEnds = all {
    c.speaking, not(c.dropped),
    happens({ ...c.quiet().endTask(c.spoken()), speaking: false }),
  }

  action userLeaves = all {
    c.life == "serving",
    happens({ ...c.tasks.foldl(c.quiet(), (now, t) => now.endTask(t)), speaking: false, life: "leaving" }),
  }

  action sessionIsDropped = all {
    c.life != "left", not(c.dropped),
    happens({ ...c.quiet(), tasks: [], life: "leaving", broken: false, dropped: true, speaking: false }),
  }

  action connectionOpens = {
    nondet at = c.lines.indices().oneOf()
    val l = c.lines[at]
    val t = c.taskOn(l.id)
    all {
      l.link == "connecting",
      happens({
        val open = c.quiet().setLine({ ...l, link: "open", rests: if (t.stage == "none") 0 else -1 })
        val asking = if (t.stage == "none") open else open.order("ask", l.id, 0)
        if (c.life == "opening") { ...asking.order("ready", 0, 0), life: "serving" } else asking
      }),
    }
  }

  action connectionBreaks = {
    nondet at = c.lines.indices().oneOf()
    val l = c.lines[at]
    val t = c.taskOn(l.id)
    all {
      l.link != "leaving",
      happens(
        if (t.stage != "none") c.quiet().giveUp(t)
        else {
          val gone = c.quiet().setLine({ ...l, link: "leaving", rests: -1 })
          if (c.life == "opening") { ...gone, life: "leaving", broken: true } else gone
        }),
    }
  }

  action connectionIsGone = {
    nondet at = c.lines.indices().oneOf()
    val l = c.lines[at]
    all {
      l.link == "leaving",
      happens({ ...c.quiet(), lines: c.lines.select(other => other.id != l.id) }),
    }
  }

  action serviceSpeaks(l: Line, after: Task => Core): bool = all {
    l.link == "open",
    c.taskOn(l.id).stage != "none",
    happens(after(c.taskOn(l.id))),
  }

  action taskStarts = {
    nondet at = c.lines.indices().oneOf()
    val l = c.lines[at]
    all {
      c.taskOn(l.id).stage == "starting",
      serviceSpeaks(l, t => {
        val running = { ...t, stage: "running", waits: -1 }
        val s = c.quiet().setTask(running)
        if (t.ended) s.endTask(running) else s
      }),
    }
  }

  action sentenceComes = {
    nondet at = c.lines.indices().oneOf()
    val l = c.lines[at]
    all {
      Set("running", "finishing").contains(c.taskOn(l.id).stage), not(c.taskOn(l.id).said),
      serviceSpeaks(l, t => c.quiet().setTask({ ...t, said: true }).order("guess", 0, t.segment)),
    }
  }

  action taskFinishes = {
    nondet at = c.lines.indices().oneOf()
    val l = c.lines[at]
    all {
      c.taskOn(l.id).stage == "finishing",
      serviceSpeaks(l, t => c.quiet().dropTask(t.segment).setLine({ ...l, rests: 0 }).order(if (t.said) "final" else "empty", 0, t.segment)),
    }
  }

  action taskFails = {
    nondet at = c.lines.indices().oneOf()
    val l = c.lines[at]
    serviceSpeaks(l, t => c.quiet().giveUp(t))
  }

  pure def nextWake(s: Core): int = {
    val lines = s.lines.foldl(REUSE, (least, l) => if (l.rests >= 0 and REUSE - l.rests < least) REUSE - l.rests else least)
    s.tasks.foldl(lines, (least, t) => if (t.waits >= 0 and START - t.waits < least) START - t.waits else least)
  }

  action timePasses = {
    nondet seconds = PASSING_TIMES.oneOf()
    all {
      seconds <= c.nextWake(),
      happens({
        ...c.quiet(),
        lines: c.lines.foldl([], (so, l) => so.append(if (l.rests >= 0) { ...l, rests: l.rests + seconds } else l)),
        tasks: c.tasks.foldl([], (so, t) => so.append(if (t.waits >= 0) { ...t, waits: t.waits + seconds } else t)),
      }.expire()),
    }
  }

  action step = any {
    segmentBegins, soundComes, segmentEnds, userLeaves, sessionIsDropped, connectionOpens, connectionBreaks,
    connectionIsGone, taskStarts, sentenceComes, taskFinishes, taskFails, timePasses,
  }

  action busyStep = any {
    segmentBegins, soundComes, segmentEnds, connectionOpens, connectionIsGone, taskStarts, sentenceComes, taskFinishes, timePasses,
  }

  val twoConnections = c.lines.select(l => l.link != "leaving").length() <= CONNECTIONS
  val oneTaskEach = c.lines.indices().forall(i => c.tasks.select(t => t.line == c.lines[i].id).length() <= 1)
  val restingIsFree = c.lines.indices().forall(i =>
    c.lines[i].rests >= 0 implies c.lines[i].link == "open" and c.taskOn(c.lines[i].id).stage == "none")
  val closedOnce = closed.indices().forall(i => closed.indices().forall(j => i == j or closed[i] != closed[j]))
  val lostOnce = losses <= 1
  val leftClean = c.life == "left" implies c.lines.length() == 0 and c.tasks.length() == 0
  val nothingForgotten = c.life == "left" and not(c.dropped) implies
    1.to(c.begun).forall(n => closed.indices().exists(i => closed[i] == n) or losses == 1)
  val youngConnections = not(oldLineAsked)
  val alwaysMoves = c.tasks.indices().forall(i => c.tasks[i].stage == "starting" implies c.tasks[i].waits >= 0)

  val safe = and {
    twoConnections, oneTaskEach, restingIsFree, closedOnce, lostOnce, leftClean, nothingForgotten, youngConnections, alwaysMoves,
  }

  val bothRun = c.tasks.select(t => t.stage == "running" or t.stage == "finishing").length() == 2
  val reused = asked.size() > c.dialled
  val replacedWhileOldLeaves = c.life == "serving" and c.lines.select(l => l.link == "leaving").length() > 0 and c.tasks.length() > 0
  val finishedAfterTheOtherFailed = c.life == "leaving" and c.broken and c.tasks.length() == 1
}

module real {
  import qwen(REUSE = 55, START = 5, SEGMENTS = 6, PASSING_TIMES = Set(1, 4, 5, 50, 55)).*
}

module small {
  import qwen(REUSE = 3, START = 2, SEGMENTS = 3, PASSING_TIMES = Set(1, 2, 3)).*
}
