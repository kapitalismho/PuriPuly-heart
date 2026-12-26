module soniox {
  const REQUESTS: int
  const PING_EVERY: int
  const PONG_LATE: int
  const FIRST_PONG_WITHIN: int
  const ATTEMPT: int
  const RESCUE: int
  const KEEP_HISTORY: bool

  pure val ATTEMPTS = 2
  pure val NO_TIMER = -1

  type Message = { what: str, number: int }

  type Machine = {
    state: str,
    sent: int,
    known: int,
    waiting: int,
    answered: int,
    offered: bool,
    attemptsLeft: int,
    rescueLeft: int,
    pingIn: int,
    pongIn: int,
    pongTells: int,
    attemptLeft: int,
  }

  type World = {
    machine: Machine,
    line: str,
    up: List[Message],
    down: List[Message],
    taken: int,
    said: int,
  }

  var world: World
  var wrong: Set[str]
  var seen: Set[str]

  pure def message(what: str, number: int): Message = { what: what, number: number }
  pure def requests(after: int, last: int): List[Message] =
    range(after + 1, last + 1).foldl([], (list, number) => list.append(message("request", number)))
  pure def answers(after: int, last: int): List[Message] =
    range(after + 1, last + 1).foldl([], (list, number) => list.append(message("answer", number)))

  pure def confirmed(m: Machine): Machine = { ...m, attemptsLeft: ATTEMPTS, rescueLeft: NO_TIMER }

  pure def ended(w: World, why: str): World = {
    ...w,
    line: if (w.line == "none") "none" else "dying",
    up: [], down: [],
    machine: { ...w.machine, state: why, pingIn: NO_TIMER, pongIn: NO_TIMER, attemptLeft: NO_TIMER },
  }

  pure def dropped(w: World, why: str): World = {
    val m = w.machine
    if (not(m.offered)) w.ended(why)
    else if (m.rescueLeft == 0) w.ended("too late")
    else {
      ...w,
      line: "dying", up: [], down: [],
      machine: {
        ...m,
        state: "dropping", pingIn: NO_TIMER, pongIn: NO_TIMER, attemptLeft: NO_TIMER,
        rescueLeft: if (m.rescueLeft == NO_TIMER) RESCUE else m.rescueLeft,
      },
    }
  }

  pure def asked(w: World): World =
    if (w.machine.state != "ready") { ...w, machine: { ...w.machine, waiting: w.machine.waiting + 1 } }
    else {
      ...w,
      up: w.up.append(message("request", w.machine.sent + 1)),
      machine: { ...w.machine, sent: w.machine.sent + 1 },
    }

  pure def ready(w: World, known: int, pingIn: int): World = {
    val m = w.machine
    {
      ...w,
      up: w.up.concat(requests(known, m.sent + m.waiting)),
      machine: { ...m, state: "ready", sent: m.sent + m.waiting, waiting: 0, known: known, pingIn: pingIn, attemptLeft: NO_TIMER },
    }
  }

  pure def opened(w: World): World =
    if (w.machine.state == "opening") { ...w, line: "open", down: [message("offer", 0)] }.ready(0, PING_EVERY)
    else { ...w, line: "open", up: [message("reconnect", w.machine.answered)] }

  pure def refused(w: World): World =
    if (w.machine.state == "opening") w.ended("not ready")
    else { ...w, line: "dying", machine: { ...w.machine, state: "dropping", attemptLeft: NO_TIMER } }

  pure def taken(w: World): World = {
    val first = w.up.head()
    val left = { ...w, up: w.up.tail() }
    if (first.what == "request") {
      ...left, taken: w.taken + 1, said: w.said + 1, down: w.down.append(message("answer", w.said + 1)),
    }
    else if (first.what == "ping") { ...left, down: w.down.append(message("pong", 0)) }
    else { ...left, down: [message("reconnected", w.taken)].concat(answers(first.number, w.said)) }
  }

  pure def heard(w: World): World = {
    val first = w.down.head()
    val left = { ...w, down: w.down.tail() }
    val m = w.machine
    if (first.what == "offer") { ...left, machine: { ...m, offered: true } }
    else if (first.what == "pong") { ...left, machine: { ...m.confirmed(), known: m.pongTells, pongIn: NO_TIMER } }
    else if (first.what == "reconnected") left.ready(first.number, 0)
    else if (first.number <= m.answered) left
    else { ...left, machine: { ...m.confirmed(), answered: first.number } }
  }

  pure def cut(w: World): World =
    if (w.machine.state == "resuming")
      { ...w, line: "dying", up: [], down: [], machine: { ...w.machine, state: "dropping", attemptLeft: NO_TIMER } }
    else w.dropped("lost")

  pure def gone(w: World): World = {
    val m = w.machine
    val alone = { ...w, line: "none" }
    if (m.state != "dropping") alone
    else if (m.rescueLeft == 0) alone.ended("too late")
    else if (m.attemptsLeft == 0) alone.ended("exhausted")
    else {
      ...alone,
      line: "connecting",
      machine: {
        ...m, state: "resuming", attemptsLeft: m.attemptsLeft - 1,
        attemptLeft: if (m.rescueLeft < ATTEMPT) m.rescueLeft else ATTEMPT,
      },
    }
  }

  pure def less(timer: int, by: int): int = if (timer == NO_TIMER) NO_TIMER else if (timer > by) timer - by else 0

  pure def timers(m: Machine): Set[int] =
    if (m.state == "ready") Set(if (m.pongIn == NO_TIMER) m.pingIn else m.pongIn)
    else if (m.state == "dropping") Set(m.rescueLeft)
    else if (m.state == "resuming") Set(m.attemptLeft)
    else Set()

  pure def passed(w: World, by: int): World = {
    val m = {
      ...w.machine,
      rescueLeft: w.machine.rescueLeft.less(by),
      pingIn: w.machine.pingIn.less(by),
      pongIn: w.machine.pongIn.less(by),
      attemptLeft: w.machine.attemptLeft.less(by),
    }
    val later = { ...w, machine: m }
    if (m.state == "ready" and m.pongIn == 0)
      if (m.offered) later.dropped("lost") else later.ended("no offer")
    else if (m.state == "ready" and m.pongIn == NO_TIMER and m.pingIn == 0) {
      ...later,
      up: w.up.append(message("ping", 0)),
      machine: { ...m, pingIn: PING_EVERY, pongTells: m.sent, pongIn: if (m.offered) PING_EVERY + PONG_LATE else FIRST_PONG_WITHIN },
    }
    else if (m.state == "dropping" and m.rescueLeft == 0) later.ended("too late")
    else if (m.state == "resuming" and m.attemptLeft == 0)
      { ...later, line: "dying", up: [], down: [], machine: { ...m, state: "dropping", attemptLeft: NO_TIMER } }
    else later
  }

  pure def alive(w: World): bool = Set("opening", "ready", "dropping", "resuming").contains(w.machine.state)

  pure def notes(before: World, after: World): Set[str] = Set(
    if (before.machine.state == "resuming" and after.machine.state == "ready" and before.taken < before.machine.sent)
      "requests are sent again" else "",
    if (before.machine.state == "resuming" and after.machine.state == "ready" and before.machine.answered < before.said)
      "answers are said again" else "",
    if (before.machine.state == "resuming" and after.machine.state == "ready" and before.machine.waiting > 0)
      "speech waited for the line" else "",
    if (before.machine.state == "resuming" and before.machine.attemptsLeft == 0 and after.machine.state == "ready")
      "the last attempt works" else "",
    if (before.machine.state == "ready" and before.machine.rescueLeft != NO_TIMER and after.machine.state == "dropping")
      "the new line drops before it is confirmed" else "",
    if (before.machine.known < after.machine.known and before.machine.state == "ready") "a pong frees requests" else "",
    if (before.alive() and not(after.alive())) after.machine.state else "",
  ).exclude(Set(""))

  pure def wrongs(before: World, after: World): Set[str] = Set(
    if (before.up.length() > 0 and before.up.head().what == "request" and after.taken > before.taken
      and before.up.head().number != after.taken) "a request is missing or comes twice" else "",
    if (after.machine.answered > before.machine.answered + 1) "an answer is missing" else "",
    if (after.machine.answered < before.machine.answered) "an answer is forgotten" else "",
  ).exclude(Set(""))

  action become(after: World): bool = all {
    world' = after,
    wrong' = wrong.union(wrongs(world, after)),
    seen' = if (KEEP_HISTORY) seen.union(notes(world, after)) else Set(),
  }

  pure val FRESH: World = {
    machine: {
      state: "opening", sent: 0, known: 0, waiting: 0, answered: 0, offered: false, attemptsLeft: ATTEMPTS,
      rescueLeft: NO_TIMER, pingIn: NO_TIMER, pongIn: NO_TIMER, pongTells: 0, attemptLeft: NO_TIMER,
    },
    line: "connecting", up: [], down: [], taken: 0, said: 0,
  }

  action init = all { world' = FRESH, wrong' = Set(), seen' = Set() }

  action again = all {
    not(world.alive()),
    world.line == "none",
    world' = FRESH,
    wrong' = wrong,
    seen' = seen,
  }

  action ask = all { world.alive(), world.machine.sent + world.machine.waiting < REQUESTS, become(world.asked()) }
  action open = all { world.alive(), world.line == "connecting", become(world.opened()) }
  action refuse = all { world.alive(), world.line == "connecting", become(world.refused()) }
  action take = all { world.line == "open", world.up.length() > 0, become(world.taken()) }
  action hear = all { world.line == "open", world.down.length() > 0, become(world.heard()) }
  action lose = all { world.line == "open", become(world.cut()) }
  action leave = all { world.line == "dying", become(world.gone()) }
  action wait = {
    nondet by = timers(world.machine).union(Set(1)).filter(by => timers(world.machine).forall(due => by <= due)).oneOf()
    all { timers(world.machine) != Set(), become(world.passed(by)) }
  }

  action step = any { ask, open, refuse, take, hear, lose, leave, wait, again }

  val nothingForgottenTooEarly = and {
    world.machine.known <= world.taken,
    world.taken <= world.machine.sent,
    world.machine.known <= world.machine.sent,
  }

  val nothingHeardTwice = world.machine.answered <= world.said

  val quietMeansAnswered =
    world.machine.state == "ready" and world.up == [] and world.down == [] implies and {
      world.machine.waiting == 0,
      world.taken == world.machine.sent,
      world.machine.answered == world.said,
    }

  val alwaysSomethingToWaitFor = and {
    Set("dropping", "resuming").contains(world.machine.state) implies and {
      world.machine.rescueLeft != NO_TIMER,
      world.machine.rescueLeft <= RESCUE,
      world.line != "none",
    },
    world.machine.state == "ready" implies world.line == "open" and world.machine.pingIn != NO_TIMER,
    world.machine.attemptsLeft >= 0,
  }

  val safe = and { wrong == Set(), nothingForgottenTooEarly, nothingHeardTwice, quietMeansAnswered, alwaysSomethingToWaitFor }

  val everythingSeen = seen == Set(
    "requests are sent again", "answers are said again", "speech waited for the line", "the last attempt works",
    "the new line drops before it is confirmed", "a pong frees requests",
    "not ready", "lost", "too late", "exhausted", "no offer",
  )
  val somethingUnseen = not(everythingSeen)
}

module real {
  import soniox(REQUESTS = 6, PING_EVERY = 1000, PONG_LATE = 250, FIRST_PONG_WITHIN = 5000, ATTEMPT = 1000, RESCUE = 2500, KEEP_HISTORY = false).*
}

module small {
  import soniox(REQUESTS = 4, PING_EVERY = 2, PONG_LATE = 1, FIRST_PONG_WITHIN = 3, ATTEMPT = 2, RESCUE = 5, KEEP_HISTORY = false).*
}

module witness {
  import soniox(REQUESTS = 6, PING_EVERY = 1000, PONG_LATE = 250, FIRST_PONG_WITHIN = 5000, ATTEMPT = 1000, RESCUE = 2500, KEEP_HISTORY = true).*
}
