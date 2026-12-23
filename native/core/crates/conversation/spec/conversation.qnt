module conversation {
  type Goal =
    | Unasked
    | Missed
    | Asked({ job: int, until: int, early: bool })
    | Done(int)

  pure val Never = -1
  pure val Writing = 0
  pure val Punctuation = 0

  pure val Pending = 0
  pure val Failed = -1
  pure val Cancelled = -2
  pure val SourceOnly = -3

  type Line = {
    id: int,
    typed: bool,
    text: int,
    closedAt: int,
    ended: str,
    goals: List[Goal],
    typingUntil: int,
  }

  type Shown = { text: int, phase: str, targets: List[int] }
  type Job = { id: int, turn: int, target: int, text: int }

  type Core = {
    now: int,
    turns: int,
    asked: int,
    targets: int,
    enabled: bool,
    available: bool,
    lines: List[Line],
    composing: int,
    jobs: Set[Job],
    screen: int -> Shown,
    typing: Set[int],
  }

  pure val RUNNING = 2
  pure val WAITING = 1

  var c: Core

  var forbidden: Set[int]
  var typedLines: Set[int]
  var remembered: Set[str]

  pure def isAsked(g: Goal): bool = match g { | Asked(_) => true | _ => false }
  pure def isUnasked(g: Goal): bool = match g { | Unasked => true | _ => false }
  pure def isDone(g: Goal): bool = match g { | Done(_) => true | _ => false }
  pure def has(l: Line, p: (Goal) => bool): bool = l.goals.indices().exists(i => p(l.goals[i]))
  pure def each(l: Line, f: (Goal) => Goal): Line = { ...l, goals: l.goals.foldl([], (gs, g) => gs.append(f(g))) }

  pure def isDraft(l: Line): bool = l.closedAt == Never
  pure def asking(l: Line): bool = l.has(isAsked)
  pure def waits(l: Line): bool = not(l.isDraft()) and not(l.asking()) and l.has(isUnasked)

  pure def phase(l: Line): str =
    if (l.ended != "") l.ended
    else if (l.isDraft()) "open"
    else if (l.has(g => not(g.isDone()))) "closed"
    else if (l.has(g => g == Done(Failed))) "failed"
    else if (l.has(g => g == Done(Cancelled))) "cancelled"
    else "complete"

  pure def over(l: Line): bool = not(Set("open", "closed").contains(l.phase()))
  pure def finished(s: Shown): bool = not(Set("open", "closed").contains(s.phase))

  pure def view(l: Line, held: bool): Shown = {
    text: l.text,
    phase: if (held) "closed" else l.phase(),
    targets: l.goals.foldl([], (ts, g) => ts.append(match g { | Done(x) => if (held) Pending else x | _ => Pending })),
  }

  pure def request(s: Core, i: int, most: int): Core = {
    val l = s.lines[i]
    l.goals.indices().filter(k => k < most and l.goals[k].isUnasked()).fold(s, (r, k) => {
      val job = r.asked + 1
      val goal = Asked({ job: job, until: r.now + 60, early: l.isDraft() })
      {
        ...r,
        asked: job,
        jobs: r.jobs.union(Set({ id: job, turn: l.id, target: k, text: l.text })),
        lines: r.lines.replaceAt(i, { ...r.lines[i], goals: r.lines[i].goals.replaceAt(k, goal) }),
      }
    })
  }

  pure def endWaiting(l: Line, why: str): Line = { ...l.each(_ => Done(SourceOnly)), ended: why }

  pure def expire(s: Core): Core = {
    ...s,
    lines: s.lines.foldl([], (ls, l) => ls.append(
      if (l.waits() and l.closedAt + 12 <= s.now) l.endWaiting("expired") else l
    )),
  }

  pure def countIf(s: Core, p: (Line) => bool): int = s.lines.indices().filter(i => p(s.lines[i])).size()
  pure def running(s: Core): int = s.countIf(l => not(l.isDraft()) and l.asking())

  pure def startClosed(s: Core): Core =
    range(0, s.lines.length()).foldl(s, (r, i) =>
      if (r.lines[i].isDraft()) r
      else if (r.lines[i].waits() and r.running() >= RUNNING) r
      else r.request(i, 9))

  pure def startDraft(s: Core): Core =
    range(0, s.lines.length()).foldl(s, (r, i) =>
      if (r.lines[i].isDraft() and r.enabled and r.available and r.running() <= RUNNING) r.request(i, 1) else r)

  pure def makeRoom(s: Core): Core = {
    val spoken = s.lines.indices().filter(i => s.lines[i].waits() and not(s.lines[i].typed))
    if (s.countIf(waits) <= WAITING or spoken == Set()) s
    else {
      val oldest = spoken.fold(s.lines.length(), (a, b) => if (a < b) a else b)
      { ...s, lines: s.lines.replaceAt(oldest, s.lines[oldest].endWaiting("failed")) }
    }
  }

  pure def isHeld(s: Core, i: int): bool =
    s.lines[i].typed and range(0, i).foldl(false, (b, k) => b or (s.lines[k].typed and not(s.lines[k].over())))

  pure def publish(s: Core): Core = {
    val shown = s.lines.indices().fold(s.screen, (m, i) => m.put(s.lines[i].id, s.lines[i].view(s.isHeld(i))))
    val left = s.lines.indices().filter(i => s.isHeld(i) or not(s.lines[i].over()))
    val leaving = s.lines.indices().exclude(left).map(i => s.lines[i].id)
    {
      ...s,
      screen: shown,
      typing: s.typing.exclude(leaving),
      lines: range(0, s.lines.length()).foldl([], (ls, i) => if (left.contains(i)) ls.append(s.lines[i]) else ls),
    }
  }

  pure def settle(s: Core): Core = s.expire().startClosed().startDraft().makeRoom().publish()

  pure def newGoals(s: Core, text: int): List[Goal] =
    if (text == Punctuation) [] else range(0, s.targets).foldl([], (gs, _) => gs.append(Unasked))

  pure def writingEnds(s: Core): Core = { ...s, composing: Never, typing: s.typing.exclude(Set(Writing)) }

  pure def untranslated(l: Line): Line = l.each(g => if (g.isUnasked()) Done(SourceOnly) else g)

  pure def draftIndex(s: Core): Set[int] = s.lines.indices().filter(i => s.lines[i].isDraft())

  pure def wanted(s: Core): Set[int] = s.lines.indices().fold(Set(), (a, i) => a.union(wantedBy(s.lines[i])))
  pure def wantedBy(l: Line): Set[int] = l.goals.indices().fold(Set(), (a, k) =>
    match l.goals[k] { | Asked(x) => a.union(Set(x.job)) | _ => a })

  pure def keptBack(s: Core): Set[int] = s.lines.indices().fold(Set(), (a, i) =>
    s.lines[i].goals.indices().fold(a, (b, k) =>
      match s.lines[i].goals[k] { | Done(x) => if (x > 0 and s.screen.get(s.lines[i].id).targets[k] != x) b.union(Set(x)) else b | _ => b }))

  action happens(after: Core, killed: Set[int]): bool = all {
    c' = settle(after),
    forbidden' = forbidden.union(killed),
    typedLines' = typedLines,
    remembered' = remembered.union(if (killed.intersect(c.keptBack()) != Set()) Set("held answer dropped") else Set()),
  }

  action init = all {
    nondet targets = Set(1, 2).oneOf()
    c' = {
      now: 0, turns: 0, asked: 0, targets: targets, enabled: true, available: true,
      lines: [], composing: Never, jobs: Set(), screen: Map(), typing: Set(),
    },
    forbidden' = Set(),
    typedLines' = Set(),
    remembered' = Set(),
  }

  action typeLine(text: int): bool = {
    val s = c.writingEnds()
    val translate = s.enabled and s.available
    val refused = text != Punctuation and translate and s.countIf(waits) >= WAITING
    val id = s.turns + 1
    val line = {
      id: id, typed: true, text: text, closedAt: s.now, ended: "", goals: s.newGoals(text),
      typingUntil: if (text == Punctuation) Never else s.now + 10,
    }
    all {
      c' = settle(
        if (refused) s
        else {
          ...s,
          turns: id,
          typing: if (text == Punctuation) s.typing else s.typing.union(Set(id)),
          lines: s.lines.append(if (translate) line else line.untranslated()),
        }),
      forbidden' = forbidden,
      typedLines' = if (refused) typedLines else typedLines.union(Set(id)),
      remembered' = remembered.union(if (refused) Set("refused") else Set()),
    }
  }

  action write(active: bool): bool = happens(
    if (active) { ...c, composing: c.now + 3, typing: c.typing.union(Set(Writing)) } else c.writingEnds(),
    Set())

  action revise(text: int): bool = {
    val drafts = c.draftIndex()
    if (drafts == Set())
      happens({
        ...c,
        turns: c.turns + 1,
        lines: c.lines.append({
          id: c.turns + 1, typed: false, text: text, closedAt: Never, ended: "", goals: c.newGoals(text), typingUntil: Never,
        }),
      }, Set())
    else {
      val i = drafts.fold(0, (_, k) => k)
      val l = c.lines[i]
      if (l.text == text) happens(c, Set())
      else happens(
        { ...c, lines: c.lines.replaceAt(i, { ...l, text: text, goals: c.newGoals(text) }) },
        c.jobs.filter(j => j.turn == l.id).map(j => j.id))
    }
  }

  action withdraw: bool = {
    val drafts = c.draftIndex()
    if (drafts == Set()) happens(c, Set())
    else {
      val i = drafts.fold(0, (_, k) => k)
      val id = c.lines[i].id
      happens({
        ...c,
        lines: range(0, c.lines.length()).foldl([], (ls, k) => if (k == i) ls else ls.append(c.lines[k])),
        screen: c.screen.keys().exclude(Set(id)).mapBy(k => c.screen.get(k)),
      }, c.jobs.filter(j => j.turn == id).map(j => j.id))
    }
  }

  action close: bool = {
    val drafts = c.draftIndex()
    if (drafts == Set()) happens(c, Set())
    else {
      val i = drafts.fold(0, (_, k) => k)
      val l = { ...c.lines[i], closedAt: c.now }.each(g => match g { | Missed => Unasked | _ => g })
      happens({ ...c, lines: c.lines.replaceAt(i, if (c.enabled and c.available) l else l.untranslated()) },
        Set())
    }
  }

  pure def afterEarly(l: Line): Goal = if (l.isDraft()) Missed else Unasked

  action hear(job: Job, ok: bool): bool = happens({
    ...c,
    jobs: c.jobs.exclude(Set(job)),
    lines: c.lines.foldl([], (ls, l) => ls.append(l.each(g => match g {
      | Asked(x) =>
          if (x.job != job.id) g
          else if (ok) Done(job.id)
          else if (x.early) l.afterEarly()
          else Done(Failed)
      | _ => g
    }))),
  }, Set())

  pure def cancelAll(s: Core): Core = {
    ...s,
    lines: s.lines.indices().fold(s.lines, (ls, i) => {
      val l = s.lines[i]
      ls.replaceAt(i, {
        ...l,
        ended: "cancelled",
        goals: range(0, l.goals.length()).foldl([], (gs, k) => gs.append(match l.goals[k] {
          | Done(x) => if (s.screen.get(l.id).targets[k] == x) Done(x) else Done(Cancelled)
          | _ => Done(Cancelled)
        })),
      })
    }),
  }

  action changeLanguages: bool = {
    val cancelled = c.cancelAll()
    happens({ ...cancelled, targets: 3 - c.targets }, c.jobs.map(j => j.id).union(c.keptBack()))
  }

  action clear: bool =
    happens(c.writingEnds().cancelAll(), c.jobs.map(j => j.id).union(c.keptBack()))

  action switchTranslation(on: bool): bool = happens({ ...c, enabled: on }, Set())

  action replaceService(available: bool): bool = happens({
    ...c,
    available: available,
    lines: c.lines.foldl([], (ls, l) => {
      val dropped = l.each(g => match g {
        | Asked(x) => if (x.early) Unasked else Done(Cancelled)
        | Missed => Unasked
        | _ => g
      })
      ls.append(if (available or l.isDraft()) dropped else dropped.untranslated())
    }),
  }, c.jobs.map(j => j.id))

  action pass(seconds: int): bool = {
    val now = c.now + seconds
    val quiet = c.lines.indices().filter(i => c.lines[i].typingUntil != Never and c.lines[i].typingUntil <= now)
      .map(i => c.lines[i].id)
    happens({
      ...c,
      now: now,
      composing: if (c.composing <= now) Never else c.composing,
      typing: c.typing.exclude(quiet).exclude(if (c.composing <= now) Set(Writing) else Set()),
      lines: c.lines.foldl([], (ls, l) => ls.append(l.each(g => match g {
        | Asked(x) => if (x.until > now) g else if (x.early) l.afterEarly() else Done(Failed)
        | _ => g
      }))),
    }, Set())
  }

  action someoneTypes = { nondet text = 0.to(3).oneOf() typeLine(text) }
  action someoneWrites = { nondet active = Set(true, false).oneOf() write(active) }
  action recognitionRevises = { nondet text = 0.to(3).oneOf() revise(text) }
  action translatorAnswers = { nondet job = c.jobs.oneOf() nondet ok = Set(true, true, false).oneOf() hear(job, ok) }
  action userSwitches = { nondet on = Set(true, false).oneOf() switchTranslation(on) }
  action serviceChanges = { nondet available = Set(true, false).oneOf() replaceService(available) }
  action timePasses = { nondet seconds = Set(1, 2, 3, 4, 10, 12, 60).oneOf() pass(seconds) }

  action step = any {
    someoneTypes, someoneTypes, someoneTypes, someoneWrites,
    recognitionRevises, recognitionRevises, close, close, withdraw,
    translatorAnswers, translatorAnswers, translatorAnswers, translatorAnswers,
    timePasses, changeLanguages, clear, userSwitches, serviceChanges,
  }

  action busyStep = any {
    someoneTypes, recognitionRevises, recognitionRevises, close, close, translatorAnswers, timePasses,
  }

  action smallStep = all { c.turns <= 2, c.asked <= 3, c.now <= 12, smallEvent }
  action smallEvent = any {
    smallType, smallRevise, withdraw, close, translatorAnswers, changeLanguages, clear, replaceService(true), pass(12),
  }
  action smallType = { nondet text = 0.to(1).oneOf() typeLine(text) }
  action smallRevise = { nondet text = 0.to(2).oneOf() revise(text) }

  pure def results(s: Shown): Set[int] = s.targets.indices().map(k => s.targets[k])

  val noOldText = c.screen.keys().forall(id => c.screen.get(id).results().intersect(forbidden) == Set())

  val nothingIsStuck = c.screen.keys().forall(id => {
    c.screen.get(id).phase == "closed" implies c.wanted() != Set()
  })

  val inOrder = typedLines.forall(b => typedLines.forall(a =>
    (a < b and c.screen.get(b).results().exists(x => x != Pending)) implies c.screen.get(a).finished()))

  val withinLimits = and {
    c.lines.indices().filter(i => c.lines[i].asking()).size() <= RUNNING + 1,
    c.countIf(waits) <= WAITING,
  }

  val signGoesOut = (c.lines == [] and c.composing == Never) implies c.typing == Set()

  val safe = and { noOldText, nothingIsStuck, inOrder, withinLimits, signGoesOut }

  val shown = c.screen.keys().map(id => c.screen.get(id))
  observation translated = shown.exists(s => s.phase == "complete" and s.results().exists(x => x > 0))
  observation inTwoLanguages = shown.exists(s => s.targets.length() == 2 and s.results().forall(x => x > 0))
  observation expired = shown.exists(s => s.phase == "expired")
  observation gaveWay = shown.exists(s => s.phase == "failed" and s.results() == Set(SourceOnly))
  observation refused = remembered.contains("refused")
  observation lateAnswer = forbidden.exists(d => not(c.jobs.exists(j => j.id == d)))
  observation heldBack = c.keptBack() != Set()
  observation heldAnswerDropped = remembered.contains("held answer dropped")
  observation earlyAnswerUsed = shown.exists(s => s.phase == "open" and s.results().exists(x => x > 0))
  observation punctuationFinished = shown.exists(s => s.text == Punctuation and s.phase == "complete")
}
