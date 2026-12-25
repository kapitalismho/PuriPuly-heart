module recognition {
  type Segment = {
    id: int,
    unsent: int,
    ended: int,
    session: int,
    sent: bool,
    due: int,
    outcome: str,
    forced: bool,
  }

  type Session = { id: int, opened: int, ready: bool, stage: str, busy: List[int], goneBy: int, overdue: bool }
  type Closed = { id: int, outcome: str }

  type Core = {
    now: int,
    power: str,
    most: int,
    open: int,
    begun: int,
    opened: int,
    segments: List[Segment],
    sessions: List[Session],
    attempts: int,
    pausedUntil: int,
    gaveUp: bool,
    trouble: bool,
    phase: str,
    active: int,
    closed: List[Closed],
    wake: int,
  }

  pure val Never = -1
  pure val WAITING = 120
  pure val ANSWER = 120
  pure val READY = 300
  pure val IDLE = 600
  pure val LONGEST = 900
  pure val LAST_WORK = 710
  pure val GONE = 300
  pure val LAST_ANSWER = 420

  var c: Core
  var sentTo: int -> Set[int]
  var answered: Set[int]
  var seen: Set[str]

  pure def least(times: Set[int]): int =
    times.exclude(Set(Never)).fold(Never, (a, b) => if (a == Never or b < a) b else a)

  pure def each(l: List[Segment], f: (Segment) => Segment): List[Segment] =
    l.foldl([], (r, x) => r.append(f(x)))
  pure def eachSession(l: List[Session], f: (Session) => Session): List[Session] =
    l.foldl([], (r, x) => r.append(f(x)))

  pure def has(l: List[a], p: (a) => bool): bool = l.indices().exists(i => p(l[i]))
  pure def unresolved(x: Segment): bool = x.outcome == ""
  pure def waits(x: Segment): bool = x.unresolved() and x.session == 0
  pure def current(s: Session): bool = Set("open", "last", "stuck").contains(s.stage)
  pure def leave(s: Core, x: Session, stage: str): Session =
    { ...x, stage: stage, goneBy: s.now + (if (stage == "finishing") LAST_ANSWER else GONE) }
  pure def isOff(s: Core): bool =
    s.power != "on" and s.segments == [] and not(s.sessions.has(x => not(x.overdue)))
  pure def owed(s: Core, id: int): bool = s.segments.has(x => x.unresolved() and x.session == id)
  pure def wanted(s: Core): bool = s.segments.has(waits)

  pure def expire(s: Core): Core = { ...s, segments: s.segments.each(x =>
    if (x.waits() and x.ended != Never and x.ended + WAITING <= s.now) { ...x, outcome: "expired" } else x
  )}

  pure def failure(x: Segment, why: str): Segment = { ...x, outcome: why }

  pure def failWaiting(s: Core): Core = { ...s, segments: s.segments.each(x =>
    if (x.waits()) x.failure("provider_recovery_exhausted") else x
  )}

  pure def refuse(s: Core): Core = {
    val attempts = s.attempts + 1
    {
      ...if (attempts == 3) s.failWaiting() else s,
      attempts: if (attempts == 3) 0 else attempts,
      trouble: true,
      pausedUntil: s.now + (if (attempts == 1) 8 else 16),
    }
  }

  pure def overdue(s: Core): Core = s.sessions.foldl(s, (r, x) =>
    if (not(x.current())) r
    else if (not(x.ready)) {
      if (x.opened + READY > s.now) r
      else { ...r, sessions: r.sessions.eachSession(y => if (y.id == x.id) s.leave(y, "closing") else y) }.refuse()
    } else {
      val over = x.opened + LONGEST <= s.now
      pure def late(y: Segment): bool =
        y.unresolved() and y.session == x.id and (over or (y.due != Never and y.due <= s.now))
      val failing = r.segments.has(late)
      {
        ...r,
        segments: r.segments.each(y =>
          if (not(late(y))) y
          else y.failure(if (y.due != Never and y.due <= s.now) "provider_final_timeout" else "provider_session_lifetime_exceeded")),
        sessions: r.sessions.eachSession(y =>
          if (y.id != x.id) y
          else if (failing) { ...y, stage: "stuck" }
          else if (over and y.stage != "stuck") s.leave(y, "finishing")
          else y),
      }
    })

  pure def relieve(s: Core): Core = {
    val r = if (s.pausedUntil != Never and s.pausedUntil <= s.now) { ...s, pausedUntil: Never } else s
    if (r.gaveUp) r.failWaiting() else r
  }

  pure def giveOne(s: Core, k: int, i: int): Core = {
    val session = s.sessions[k]
    val x = s.segments[i]
    val given =
      if (x.waits() and session.stage == "open" and session.busy.length() < s.most
          and s.segments.indices().forall(j => j < i implies not(s.segments[j].waits())))
        { ...x, session: session.id }
      else x
    if (given.session != session.id or not(x.unresolved())) s
    else {
      ...s,
      segments: s.segments.replaceAt(i, if (given.ended != Never and given.due == Never) { ...given, due: s.now + ANSWER } else given),
      sessions: if (x.session == given.session) s.sessions
        else s.sessions.replaceAt(k, { ...session, busy: session.busy.append(x.id) }),
    }
  }

  pure def give(s: Core): Core = s.sessions.indices().fold(s, (r, k) => {
    val x = r.sessions[k]
    if (not(x.current()) or not(x.ready)) r
    else {
      val tired = x.stage == "open" and x.opened + LAST_WORK <= s.now
      val t = if (tired) { ...r, sessions: r.sessions.replaceAt(k, { ...x, stage: "last" }) } else r
      range(0, t.segments.length()).foldl(t, (u, i) => u.giveOne(k, i))
    }
  })

  pure def idleAt(s: Core): int =
    if (s.open != 0 or s.segments.has(unresolved)) Never else s.active + IDLE

  pure def retire(s: Core): Core = { ...s, sessions: s.sessions.eachSession(x => {
    val unwanted = s.power != "on" and not(s.wanted())
    val owes = s.owed(x.id)
    val idle = s.idleAt() != Never and s.idleAt() <= s.now
    if (not(x.current())) x
    else if (not(x.ready)) if (unwanted) s.leave(x, "closing") else x
    else if (owes) x
    else if (x.stage == "stuck") s.leave(x, "closing")
    else if (unwanted or x.stage == "last" or idle) s.leave(x, "finishing")
    else x
  })}

  pure def unreleased(s: Core): Core = { ...s, sessions: s.sessions.eachSession(x =>
    if (x.goneBy == Never or x.goneBy > s.now) x
    else if (x.stage == "finishing") s.leave(x, "closing")
    else { ...x, goneBy: Never, overdue: true })}

  pure def connect(s: Core): Core =
    if (s.wanted() and s.sessions.has(x => x.overdue)) { ...s.failWaiting(), trouble: true }
    else
    if (not(s.wanted()) or s.sessions != [] or s.pausedUntil != Never or s.gaveUp) s
    else {
      ...s,
      opened: s.opened + 1,
      sessions: [{ id: s.opened + 1, opened: s.now, ready: false, stage: "open", busy: [], goneBy: Never, overdue: false }],
    }

  pure def tell(s: Core): Core = {
    val split = s.segments.foldl({ closed: s.closed, rest: [] }, (r, x) =>
      if (r.rest == [] and x.outcome != "" and (x.ended != Never or x.forced))
        { ...r, closed: r.closed.append({ id: x.id, outcome: x.outcome }) }
      else { ...r, rest: r.rest.append(x) })
    { ...s, closed: split.closed, segments: split.rest }
  }

  pure def wakeAt(s: Core): int = {
    val segments = s.segments.indices().map(i => {
      val x = s.segments[i]
      if (not(x.unresolved())) Never
      else if (x.session != 0) x.due
      else if (x.ended == Never) Never
      else x.ended + WAITING
    })
    val sessions = s.sessions.indices().map(i => {
      val x = s.sessions[i]
      if (not(x.current())) Never
      else if (not(x.ready)) x.opened + READY
      else least(Set(x.opened + LONGEST, s.idleAt()))
    })
    val pause = if (s.wanted()) s.pausedUntil else Never
    val gone = s.sessions.indices().map(i => s.sessions[i].goneBy)
    least(segments.union(sessions).union(gone).union(Set(pause)))
  }

  pure def phaseOf(s: Core): str =
    if (s.power != "on") if (s.isOff()) "off" else "stopping"
    else if (s.gaveUp) "failed"
    else if (s.sessions.has(x => x.current() and x.ready)) "ready"
    else if (not(s.sessions.has(current)) and not(s.wanted())) "idle"
    else if (s.trouble or s.attempts > 0) "reconnecting"
    else "connecting"

  pure def advance(s: Core): Core = {
    val r = s.expire().overdue().unreleased().relieve().give().retire().connect().tell()
    val over = r.isOff()
    val t = if (over) { ...r, attempts: 0, pausedUntil: Never, gaveUp: false, trouble: false } else r
    { ...t, wake: t.wakeAt(), phase: t.phaseOf() }
  }

  pure def seriesEnded(old: Core, new: Core): bool = old.attempts == 2 and new.attempts == 0 and new.trouble

  pure def reasons(old: Core, new: Core): Set[str] =
    range(old.closed.length(), new.closed.length()).foldl(Set(), (r, i) => r.union(Set(new.closed[i].outcome)))
      .union(if (old.seriesEnded(new)) Set("series ended") else Set())
      .union(if (old.trouble and not(new.trouble) and new.sessions.has(x => x.ready)) Set("outage over") else Set())
      .union(if (new.sessions.has(x => x.overdue)) Set("never released") else Set())
      .union(if (new.gaveUp) Set("gave up") else Set())
      .union(if (new.opened > 1 and new.sessions.has(x => x.ready)) Set("reconnected") else Set())
      .union(if (new.sessions.has(x => x.stage == "finishing") and new.segments == [] and new.power == "on") Set("idle close") else Set())

  action happens(s: Core): bool = {
    val new = s.advance()
    all {
      c' = new,
      sentTo' = sentTo,
      answered' = answered,
      seen' = seen.union(reasons(c, new)),
    }
  }

  action ignored: bool = happens(c)

  action start(most: int): bool = all {
    c' = {
      now: 10, power: "on", most: most, open: 0, begun: 0, opened: 0, segments: [], sessions: [],
      attempts: 0, pausedUntil: Never, gaveUp: false, trouble: false, phase: "idle", active: 10, closed: [], wake: Never,
    },
    sentTo' = 1.to(5).mapBy(_ => Set()),
    answered' = Set(),
    seen' = Set(),
  }

  action init = { nondet most = Set(1, 2).oneOf() start(most) }

  action earBegins: bool = all {
    c.open == 0,
    c.begun < 5,
    if (c.power != "on") ignored
    else happens({
      ...c,
      begun: c.begun + 1,
      open: c.begun + 1,
      active: c.now,
      segments: c.segments.append({
        id: c.begun + 1, unsent: 1, ended: Never, session: 0, sent: false, due: Never, outcome: "", forced: false,
      }),
    })
  }

  action earHears: bool = all {
    c.open != 0,
    happens({
      ...c,
      active: c.now,
      segments: c.segments.each(x =>
        if (x.id == c.open and x.unresolved()) { ...x, unsent: x.unsent + 1 } else x),
    })
  }

  action earEnds: bool = all {
    c.open != 0,
    happens({ ...c, open: 0, segments: c.segments.each(x => if (x.id == c.open) { ...x, ended: c.now } else x) })
  }

  action earBreaks: bool = all {
    c.open != 0,
    happens({
      ...c,
      open: 0,
      segments: c.segments.each(x =>
        if (x.id != c.open) x
        else { ...x, ended: c.now, outcome: if (x.unresolved()) "cancelled" else x.outcome }),
      sessions: c.sessions.eachSession(x =>
        if (x.current() and x.busy.has(b => b == c.open)) { ...x, stage: "stuck" } else x),
    })
  }

  action userStarts: bool =
    happens({ ...c, power: "on", active: c.now, attempts: 0, pausedUntil: Never, gaveUp: false, trouble: false })

  action userStops: bool = happens({
    ...c,
    power: "off",
    open: 0,
    active: c.now,
    attempts: 0,
    pausedUntil: Never,
    gaveUp: false,
    trouble: false,
    segments: c.segments.each(x => {
      ...x, forced: true, outcome: if (x.unresolved() or x.id == c.open) "cancelled" else x.outcome,
    }),
    sessions: c.sessions.eachSession(x =>
      if (x.stage == "lost" or x.stage == "closing") x else c.leave(x, "closing")),
  })

  action lastWordsPass: bool = happens({
    ...c,
    power: "finishing",
    open: 0,
    active: c.now,
    segments: c.segments.each(x =>
      if (x.id == c.open) { ...x, forced: true, outcome: "cancelled" } else x),
    sessions: c.sessions.eachSession(x =>
      if (x.current() and x.busy.has(b => b == c.open)) { ...x, stage: "stuck" } else x),
  })

  pure def heeds(s: Session): bool = s.stage != "closing" and s.stage != "lost"

  action serviceIsReady(id: int): bool = all {
    c.sessions.has(x => x.id == id and not(x.ready) and x.stage != "lost"),
    happens({
      ...c,
      active: if (c.sessions.has(x => x.id == id and x.heeds())) c.now else c.active,
      trouble: c.trouble and not(c.sessions.has(x => x.id == id and x.heeds())),
      sessions: c.sessions.eachSession(x => if (x.id == id and x.heeds()) { ...x, ready: true } else x),
    })
  }

  action serviceSends(id: int): bool = all {
    c.segments.has(x => x.id == id and x.session != 0 and x.unsent > 0 and x.unresolved()),
    c' = {
      ...c, segments: c.segments.each(x => if (x.id == id) { ...x, unsent: 0, sent: true } else x),
    }.advance(),
    sentTo' = sentTo.set(id, sentTo.get(id).union(Set(c.sessions[0].id))),
    answered' = answered,
    seen' = seen,
  }

  action serviceAnswers(id: int): bool = all {
    c.sessions.has(x => x.ready and x.stage != "lost" and x.busy.has(b => b == id)),
    not(answered.contains(id)),
    c.closed.has(x => x.id == id) or c.segments.has(x => x.id == id and x.ended != Never),
    {
      val heard = c.sessions.has(x => x.heeds() and x.busy.has(b => b == id))
      val fits = heard and c.segments.has(x => x.id == id and x.unresolved())
      val new = {
        ...c,
        active: if (fits) c.now else c.active,
        attempts: if (fits) 0 else c.attempts,
        segments: c.segments.each(x => if (fits and x.id == id) { ...x, outcome: "final" } else x),
        sessions: c.sessions.eachSession(x =>
          if (x.heeds()) { ...x, busy: x.busy.select(b => b != id) } else x),
      }.advance()
      all {
        c' = new,
        sentTo' = sentTo,
        answered' = answered.union(Set(id)),
        seen' = seen.union(reasons(c, new)).union(if (fits) Set() else Set("late answer")),
      }
    }
  }

  pure def lose(s: Core, id: int, why: str): Core = {
    ...s,
    segments: s.segments.each(x =>
      if (x.session != id or not(x.unresolved())) x
      else if (x.sent) x.failure(why)
      else { ...x, session: 0, due: Never }),
  }

  action serviceIsLost(id: int): bool = all {
    c.sessions.has(x => x.id == id and x.stage != "lost"),
    if (c.sessions.has(x => x.id == id and x.stage == "closing")) ignored
    else {
      val planned = c.sessions.has(x => x.id == id and x.stage == "finishing")
      val r = { ...c.lose(id, "gone"),
        sessions: c.sessions.eachSession(x => if (x.id == id) c.leave(x, "lost") else x) }
      happens(if (planned) r else r.refuse())
    }
  }

  action serviceRefuses(id: int): bool = all {
    c.sessions.has(x => x.id == id and Set("open", "last", "stuck").contains(x.stage)),
    happens({ ...c.lose(id, "gone").failWaiting(),
      sessions: c.sessions.eachSession(x => if (x.id == id) c.leave(x, "lost") else x),
      attempts: c.attempts + 1, pausedUntil: Never, gaveUp: true, trouble: true }),
  }

  action serviceRetires(id: int): bool = all {
    c.sessions.has(x => x.id == id and x.ready),
    happens({ ...c, sessions: c.sessions.eachSession(x =>
      if (x.id == id and x.stage == "open") { ...x, stage: "last" } else x) })
  }

  action serviceIsReleased(id: int): bool = {
    val x = c.sessions[0]
    all {
      x.id == id,
      x.stage == "lost" or x.stage == "closing" or x.stage == "finishing",
      happens({ ...c, sessions: [] })
    }
  }

  action pass(tenths: int): bool = happens({ ...c, now: c.now + tenths })

  action clockWakes: bool = all { c.wake != Never, happens({ ...c, now: c.wake }) }

  action clockPasses(tenths: int): bool = all { c.wake == Never or c.now + tenths < c.wake, pass(tenths) }

  action ready = all { c.sessions != [], { nondet id = c.sessions.indices().map(i => c.sessions[i].id).oneOf() serviceIsReady(id) } }
  action sends = all { c.begun > 0, { nondet id = 1.to(c.begun).oneOf() serviceSends(id) } }
  action answers = all { c.begun > 0, { nondet id = 1.to(c.begun).oneOf() serviceAnswers(id) } }
  action loses = all { c.sessions != [], { nondet id = c.sessions.indices().map(i => c.sessions[i].id).oneOf() serviceIsLost(id) } }
  action refuses = all { c.sessions != [], { nondet id = c.sessions.indices().map(i => c.sessions[i].id).oneOf() serviceRefuses(id) } }
  action retires = all { c.sessions != [], { nondet id = c.sessions.indices().map(i => c.sessions[i].id).oneOf() serviceRetires(id) } }
  action releases = all { c.sessions != [], { nondet id = c.sessions.indices().map(i => c.sessions[i].id).oneOf() serviceIsReleased(id) } }
  action passes = { nondet tenths = Set(1, 5, 40, 110, 300).oneOf() clockPasses(tenths) }

  action step = any {
    earBegins, earBegins, earHears, earEnds, earEnds, earBreaks,
    ready, ready, ready, sends, sends, answers, answers, answers, loses, releases, releases, releases, retires,
    passes, clockWakes, refuses, userStops, lastWordsPass, userStarts,
  }

  action roughStep = any {
    earBegins, earEnds, ready, sends, loses, loses, releases, releases, clockWakes, clockWakes, passes,
  }

  pure def closedIds(s: Core): List[int] = s.closed.foldl([], (r, x) => r.append(x.id))

  val oneResultInOrder = c.closedIds() == range(1, c.closed.length() + 1)
  val nothingForgotten = c.closed.length() + c.segments.length() == c.begun
  val neverTwice = sentTo.keys().forall(id => sentTo.get(id).size() <= 1)
  val oneSessionAtOnce = c.sessions.length() <= 1
  val stopsForGood = c.power == "off" implies and {
    c.segments == [],
    c.sessions.indices().forall(i => not(c.sessions[i].current())),
  }
  val noCloseWhileDue = c.sessions.indices().forall(i =>
    not(c.sessions[i].current()) implies not(c.owed(c.sessions[i].id)))
  val nothingIsStuck = c.segments.has(x => x.ended != Never and x.unresolved()) implies c.wake != Never
  val outageEnds = and {
    (not(c.trouble) and c.power == "on") implies not(c.gaveUp),
    (c.power != "on" and c.sessions == [] and c.segments == []) implies (c.wake == Never and not(c.trouble)),
  }
  val wakesLater = c.wake == Never or c.wake > c.now

  val safe = and {
    oneResultInOrder, nothingForgotten, neverTwice, oneSessionAtOnce,
    stopsForGood, noCloseWhileDue, nothingIsStuck, wakesLater, outageEnds,
  }

  observation finals = seen.contains("final")
  observation expired = seen.contains("expired")
  observation cancelled = seen.contains("cancelled")
  observation lostWithSound = seen.contains("gone")
  observation answeredLate = seen.contains("late answer")
  observation finalTimeout = seen.contains("provider_final_timeout")
  observation tooOld = seen.contains("provider_session_lifetime_exceeded")
  observation gaveUp = seen.contains("gave up")
  observation threeInVain = seen.contains("series ended")
  observation outageOver = seen.contains("outage over")
  observation failedAtOnce = seen.contains("provider_recovery_exhausted")
  observation reconnected = seen.contains("reconnected")
  observation idleClose = seen.contains("idle close")
  observation neverReleased = seen.contains("never released")
  observation twoAtOnce = c.sessions.has(x => x.busy.length() == 2)
}
