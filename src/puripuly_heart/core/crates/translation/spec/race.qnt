module race {
  const SECOND_REQUEST_AFTER: int
  const OTHER_ROUTE_AFTER: int
  const TRIAL_WINDOW: int
  const LOSER_GRACE: int
  const OTHER_ROUTE_STAYS: int
  const WAIT_BETWEEN_TIMERS: int
  const KEEP_HISTORY: bool

  pure val LINES = Set(0, 1)

  pure val TRIAL_OF_USUAL_ROUTE = -1
  pure val FIRST_REQUEST = 0
  pure val SECOND_REQUEST = 1
  pure val OTHER_ROUTE_REQUEST = 2
  pure val NOBODY = 9
  pure val ORDINARY_REQUESTS = Set(FIRST_REQUEST, SECOND_REQUEST, OTHER_ROUTE_REQUEST)
  pure val ALL_REQUESTS = ORDINARY_REQUESTS.union(Set(TRIAL_OF_USUAL_ROUTE))

  type Line = {
    phase: str,
    startsOnOtherRoute: bool,
    waitedFor: int,
    asked: int -> str,
    trialTimeLeft: int,
    loserTimeLeft: int,
    winner: int,
  }

  type World = {
    otherRoutePreferred: bool,
    timeToNextTrial: int,
    trialUnderWay: bool,
    lines: int -> Line,
  }

  var current: World
  var seen: Set[str]
  var wrong: Set[str]

  pure val IDLE: Line = {
    phase: "idle", startsOnOtherRoute: false, waitedFor: 0, asked: ALL_REQUESTS.mapBy(_ => "no"), trialTimeLeft: 0, loserTimeLeft: 0, winner: NOBODY,
  }

  pure def is(l: Line, who: int, how: Set[str]): bool = how.contains(l.asked.get(who))
  pure def anyone(l: Line, how: Set[str]): bool = ALL_REQUESTS.exists(who => l.is(who, how))
  pure def settled(l: Line): bool = l.phase != "idle" and l.phase != "asking" and not(l.anyone(Set("running")))

  pure def secondDue(l: Line): bool = and {
    l.is(SECOND_REQUEST, Set("no")),
    l.waitedFor >= SECOND_REQUEST_AFTER or l.is(FIRST_REQUEST, Set("failed", "refused")),
  }

  pure def refused(l: Line): bool = l.is(FIRST_REQUEST, Set("refused")) or l.is(SECOND_REQUEST, Set("refused"))

  pure def otherDue(l: Line): bool = and {
    not(l.startsOnOtherRoute),
    not(l.refused()),
    l.is(OTHER_ROUTE_REQUEST, Set("no")),
    l.waitedFor >= OTHER_ROUTE_AFTER or l.is(FIRST_REQUEST, Set("failed")) or l.is(SECOND_REQUEST, Set("failed")),
  }

  pure def nothingLeft(l: Line): bool = and {
    not(l.anyone(Set("running"))),
    not(l.is(SECOND_REQUEST, Set("no"))),
    l.startsOnOtherRoute or l.refused() or not(l.is(OTHER_ROUTE_REQUEST, Set("no"))),
  }

  pure def proceed(world: World, id: int): World = {
    val l = world.lines.get(id)
    if (l.phase != "asking") world
    else {
      val second = if (l.secondDue()) { ...l, asked: l.asked.set(SECOND_REQUEST, "running") } else l
      val moves = second.otherDue()
      val asked = if (moves) { ...second, asked: second.asked.set(OTHER_ROUTE_REQUEST, "running") } else second
      val done = if (asked.nothingLeft()) { ...asked, phase: "failed", waitedFor: 0 } else asked
      { ...world, lines: world.lines.set(id, done) }
    }
  }

  pure def trialOver(world: World, answered: bool): World =
    if (answered and world.otherRoutePreferred) { ...world, trialUnderWay: false, otherRoutePreferred: false, timeToNextTrial: 0 }
    else { ...world, trialUnderWay: false, timeToNextTrial: if (world.otherRoutePreferred) OTHER_ROUTE_STAYS else 0 }

  pure def begun(world: World, id: int): World = {
    val tries = world.otherRoutePreferred and world.timeToNextTrial == 0 and not(world.trialUnderWay)
    val asked = IDLE.asked.set(FIRST_REQUEST, "running").set(TRIAL_OF_USUAL_ROUTE, if (tries) "running" else "no")
    val l = { ...IDLE, phase: "asking", startsOnOtherRoute: world.otherRoutePreferred, asked: asked, trialTimeLeft: if (tries) TRIAL_WINDOW else 0 }
    val waits = if (tries) { ...world, trialUnderWay: true, timeToNextTrial: OTHER_ROUTE_STAYS } else world
    { ...waits, lines: waits.lines.set(id, l) }
  }

  pure def heard(world: World, id: int, who: int): World = {
    val l = { ...world.lines.get(id), asked: world.lines.get(id).asked.set(who, "answered") }
    val untried = if (who == TRIAL_OF_USUAL_ROUTE) { ...l, trialTimeLeft: 0 } else l
    val won =
      if (l.phase != "asking") untried
      else {
        ...untried,
        phase: "answered",
        waitedFor: 0,
        winner: who,
        loserTimeLeft: if (ORDINARY_REQUESTS.exists(who => l.is(who, Set("running")))) LOSER_GRACE else 0,
      }
    val after = { ...world, lines: world.lines.set(id, won) }
    if (who == TRIAL_OF_USUAL_ROUTE) after.trialOver(true)
    else if (l.phase == "asking" and who == OTHER_ROUTE_REQUEST and not(world.otherRoutePreferred))
      { ...after, otherRoutePreferred: true, timeToNextTrial: OTHER_ROUTE_STAYS }
    else after
  }

  pure def missed(world: World, id: int, who: int, how: str): World = {
    val l = { ...world.lines.get(id), asked: world.lines.get(id).asked.set(who, how) }
    val untried = if (who == TRIAL_OF_USUAL_ROUTE) { ...l, trialTimeLeft: 0 } else l
    val after = { ...world, lines: world.lines.set(id, untried) }
    (if (who == TRIAL_OF_USUAL_ROUTE) after.trialOver(false) else after).proceed(id)
  }

  pure def stop(l: Line, whom: Set[int]): Line =
    { ...l, asked: ALL_REQUESTS.mapBy(who =>
        if (whom.contains(who) and l.is(who, Set("running"))) "stopped" else l.asked.get(who)) }

  pure def left(world: World, id: int): World = {
    val l = world.lines.get(id)
    val after = {
      ...world,
      lines: world.lines.set(id, { ...l.stop(ALL_REQUESTS), phase: "left", trialTimeLeft: 0, waitedFor: 0 }),
    }
    if (l.trialTimeLeft > 0) { ...after, trialUnderWay: false, timeToNextTrial: 0 } else after
  }

  pure def less(time: int, by: int): int = if (time > by) time - by else 0

  pure def later(l: Line, by: int): Line = {
    ...l,
    waitedFor: if (l.phase == "asking" and l.waitedFor + by < OTHER_ROUTE_AFTER) l.waitedFor + by
         else if (l.phase == "asking") OTHER_ROUTE_AFTER else 0,
  }

  pure def aged(world: World, id: int, by: int): World = {
    val l = world.lines.get(id).later(by)
    val trialEnds = l.trialTimeLeft > 0 and l.trialTimeLeft <= by
    val graceEnds = l.loserTimeLeft > 0 and l.loserTimeLeft <= by
    val untried = if (trialEnds) l.stop(Set(TRIAL_OF_USUAL_ROUTE)) else l
    val alone = if (graceEnds) untried.stop(ORDINARY_REQUESTS) else untried
    val after = {
      ...world,
      lines: world.lines.set(id, { ...alone, trialTimeLeft: l.trialTimeLeft.less(by), loserTimeLeft: l.loserTimeLeft.less(by) }),
    }
    (if (trialEnds) after.trialOver(false) else after).proceed(id)
  }

  pure def timers(world: World): Set[int] =
    LINES.map(id => {
      val l = world.lines.get(id)
      Set(
        l.trialTimeLeft,
        l.loserTimeLeft,
        if (l.phase == "asking" and l.is(SECOND_REQUEST, Set("no"))) SECOND_REQUEST_AFTER - l.waitedFor else 0,
        if (l.phase == "asking" and not(l.startsOnOtherRoute) and not(l.refused()) and l.is(OTHER_ROUTE_REQUEST, Set("no"))) OTHER_ROUTE_AFTER - l.waitedFor
        else 0,
      )
    }).flatten().union(Set(world.timeToNextTrial)).filter(left => left > 0)

  pure def passed(world: World, by: int): World =
    { ...world, timeToNextTrial: world.timeToNextTrial.less(by) }.aged(0, by).aged(1, by)

  pure def notes(before: World, after: World): Set[str] =
    LINES.map(id => {
      val old = before.lines.get(id)
      val new = after.lines.get(id)
      Set(
        if (new.phase == "answered" and old.phase == "asking" and new.winner == TRIAL_OF_USUAL_ROUTE) "the trial wins" else "",
        if (new.phase == "answered" and old.phase == "asking" and new.winner == FIRST_REQUEST) "the first wins" else "",
        if (new.phase == "answered" and old.phase == "asking" and new.winner == SECOND_REQUEST) "the second wins" else "",
        if (new.phase == "answered" and old.phase == "asking" and new.winner == OTHER_ROUTE_REQUEST) "the other wins" else "",
        if (old.phase == "answered" and old.asked != new.asked and new.anyone(Set("stopped"))) "a loser is stopped" else "",
        if (old.phase == "answered" and old.asked != new.asked and not(new.anyone(Set("stopped")))) "a loser answers late" else "",
        if (new.phase == "failed" and old.phase == "asking") "everyone failed" else "",
        if (new.phase == "left" and old.phase == "asking" and old.trialTimeLeft > 0) "the caller leaves a trial" else "",
        if (new.phase == "asking" and new.refused() and new.is(OTHER_ROUTE_REQUEST, Set("no")) and not(new.startsOnOtherRoute)) "refused, other not asked" else "",
        if (old.trialTimeLeft > 0 and new.is(TRIAL_OF_USUAL_ROUTE, Set("stopped")) and new.phase != "left") "the trial takes too long" else "",
      )
    }).flatten().union(Set(
      if (before.otherRoutePreferred and not(after.otherRoutePreferred)) "the usual route is back" else "",
      if (not(before.otherRoutePreferred) and after.otherRoutePreferred) "the other route is preferred" else "",
      if (LINES.forall(id => after.lines.get(id).phase == "asking")) "two at once" else "",
      if (before.trialUnderWay and LINES.exists(id => before.lines.get(id).phase == "idle"
        and after.lines.get(id).phase == "asking" and not(after.lines.get(id).is(TRIAL_OF_USUAL_ROUTE, Set("running")))))
        "a line begins during a trial" else "",
    )).exclude(Set(""))

  pure def wrongs(before: World, after: World): Set[str] =
    LINES.map(id => {
      val old = before.lines.get(id)
      val new = after.lines.get(id)
      val asksOther = old.is(OTHER_ROUTE_REQUEST, Set("no")) and not(new.is(OTHER_ROUTE_REQUEST, Set("no")))
      Set(
        if (old.phase == "answered" and new.phase == "answered" and old.winner != new.winner)
          "the answer changed" else "",
        if (asksOther and new.refused()) "the other route is asked what was refused" else "",
        if (asksOther and before.otherRoutePreferred and new.startsOnOtherRoute) "the other route is asked twice over" else "",
        if (old.is(TRIAL_OF_USUAL_ROUTE, Set("running")) and new.is(TRIAL_OF_USUAL_ROUTE, Set("answered")) and after.otherRoutePreferred)
          "a good trial changes nothing" else "",
        if (new.phase != "left" and old.is(TRIAL_OF_USUAL_ROUTE, Set("running")) and new.is(TRIAL_OF_USUAL_ROUTE, Set("failed", "refused", "stopped")) and after.timeToNextTrial != OTHER_ROUTE_STAYS)
          "a bad trial does not wait an hour" else "",
        if (new.phase == "left" and old.is(TRIAL_OF_USUAL_ROUTE, Set("running")) and after.timeToNextTrial != 0)
          "a trial nobody waited for keeps the next one waiting" else "",
      )
    }).flatten().union(Set(
      if (not(before.otherRoutePreferred) and after.otherRoutePreferred and not(LINES.exists(id =>
        before.lines.get(id).phase == "asking" and after.lines.get(id).winner == OTHER_ROUTE_REQUEST)))
        "a route that did not win is preferred" else "",
      if (before.otherRoutePreferred and not(after.otherRoutePreferred) and not(LINES.exists(id =>
        before.lines.get(id).is(TRIAL_OF_USUAL_ROUTE, Set("running")) and after.lines.get(id).is(TRIAL_OF_USUAL_ROUTE, Set("answered")))))
        "the usual route is back without a trial" else "",
    )).exclude(Set(""))

  action become(after: World): bool = all {
    current' = after,
    wrong' = wrong.union(wrongs(current, after)),
    seen' = if (KEEP_HISTORY) seen.union(notes(current, after)) else Set(),
  }

  action begin = {
    nondet id = LINES.oneOf()
    all { current.lines.get(id).phase == "idle", become(current.begun(id)) }
  }

  action clear = {
    nondet id = LINES.oneOf()
    all { current.lines.get(id).settled(), become({ ...current, lines: current.lines.set(id, IDLE) }) }
  }

  action answers = {
    nondet id = LINES.oneOf()
    nondet who = ALL_REQUESTS.oneOf()
    all { current.lines.get(id).is(who, Set("running")), become(current.heard(id, who)) }
  }

  action fails = {
    nondet id = LINES.oneOf()
    nondet who = ALL_REQUESTS.oneOf()
    nondet how = Set("failed", "refused").oneOf()
    all { current.lines.get(id).is(who, Set("running")), become(current.missed(id, who, how)) }
  }

  action leave = {
    nondet id = LINES.oneOf()
    all { current.lines.get(id).phase == "asking", become(current.left(id)) }
  }

  action wait = {
    nondet by = timers(current).union(Set(WAIT_BETWEEN_TIMERS)).filter(by => timers(current).forall(due => by <= due)).oneOf()
    become(current.passed(by))
  }

  action init = {
    nondet preferred = Set(true, false).oneOf()
    all {
      current' = { otherRoutePreferred: preferred, timeToNextTrial: 0, trialUnderWay: false, lines: LINES.mapBy(_ => IDLE) },
      seen' = Set(),
      wrong' = Set(),
    }
  }

  action step = any { begin, clear, answers, fails, leave, wait }

  pure def running(world: World, who: int): Set[int] =
    LINES.filter(id => world.lines.get(id).is(who, Set("running")))

  val oneTrial = and {
    running(current, TRIAL_OF_USUAL_ROUTE).size() <= 1,
    current.trialUnderWay == (running(current, TRIAL_OF_USUAL_ROUTE).size() == 1),
    current.trialUnderWay implies current.otherRoutePreferred,
  }

  val noAnswerIsLost = LINES.forall(id => {
    val l = current.lines.get(id)
    and {
      l.phase == "answered" iff (l.winner != NOBODY and l.is(l.winner, Set("answered"))),
      Set("failed", "asking").contains(l.phase) implies not(l.anyone(Set("answered"))),
    }
  })

  val nobodyIsForgotten = LINES.forall(id => {
    val l = current.lines.get(id)
    and {
      Set("failed", "left").contains(l.phase) implies not(l.anyone(Set("running"))),
      l.phase == "answered" and ORDINARY_REQUESTS.exists(who => l.is(who, Set("running"))) implies l.loserTimeLeft > 0,
      l.is(TRIAL_OF_USUAL_ROUTE, Set("running")) iff l.trialTimeLeft > 0,
    }
  })

  val askedInTime = LINES.forall(id => {
    val l = current.lines.get(id)
    l.phase == "asking" implies and {
      l.waitedFor >= SECOND_REQUEST_AFTER implies not(l.is(SECOND_REQUEST, Set("no"))),
      l.is(FIRST_REQUEST, Set("failed", "refused")) implies not(l.is(SECOND_REQUEST, Set("no"))),
      l.waitedFor >= OTHER_ROUTE_AFTER and not(l.startsOnOtherRoute) and not(l.refused()) implies not(l.is(OTHER_ROUTE_REQUEST, Set("no"))),
    }
  })

  val otherRouteOnlyForAReason = LINES.forall(id => {
    val l = current.lines.get(id)
    and {
      l.startsOnOtherRoute implies l.is(OTHER_ROUTE_REQUEST, Set("no")),
      l.is(TRIAL_OF_USUAL_ROUTE, Set("running")) implies l.startsOnOtherRoute,
    }
  })

  val preferenceHasATerm = and {
    not(current.otherRoutePreferred) implies current.timeToNextTrial == 0 and not(current.trialUnderWay),
    current.timeToNextTrial <= OTHER_ROUTE_STAYS,
  }

  val safe = and {
    wrong == Set(),
    oneTrial,
    noAnswerIsLost,
    nobodyIsForgotten,
    askedInTime,
    otherRouteOnlyForAReason,
    preferenceHasATerm,
  }

  val everythingSeen = seen == Set(
    "the trial wins", "the first wins", "the second wins", "the other wins", "a loser is stopped",
    "a loser answers late", "everyone failed", "the caller leaves a trial", "refused, other not asked",
    "the trial takes too long", "the usual route is back", "the other route is preferred", "two at once",
    "a line begins during a trial",
  )
  val somethingUnseen = not(everythingSeen)
}

module real {
  import race(SECOND_REQUEST_AFTER = 1300, OTHER_ROUTE_AFTER = 4000, TRIAL_WINDOW = 1300, LOSER_GRACE = 50, OTHER_ROUTE_STAYS = 3600000, WAIT_BETWEEN_TIMERS = 650, KEEP_HISTORY = true).*
}

module small {
  import race(SECOND_REQUEST_AFTER = 2, OTHER_ROUTE_AFTER = 6, TRIAL_WINDOW = 2, LOSER_GRACE = 1, OTHER_ROUTE_STAYS = 7, WAIT_BETWEEN_TIMERS = 1, KEEP_HISTORY = false).*
}
