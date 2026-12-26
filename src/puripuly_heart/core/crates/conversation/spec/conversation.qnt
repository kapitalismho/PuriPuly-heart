module conversation {
  type Goal =
    | Unasked
    | Missed
    | Refused
    | Asked({ job: int, until: int, early: bool, sure: bool })
    | Done(int)

  pure val Never = -1
  pure val Writing = 0
  pure val Punctuation = 0
  pure val WithPeriod = 10

  pure val Pending = 0
  pure val Failed = -1
  pure val Cancelled = -2
  pure val SourceOnly = -3

  pure val GRACE = 4
  pure val PATIENCE = 30
  pure val COMPOSING = 30
  pure val SUBMITTED = 100
  pure val WAIT = 120
  pure val ANSWER = 600

  type Line = {
    id: int,
    typed: bool,
    hidden: bool,
    outdated: bool,
    askedOn: bool,
    eager: bool,
    admitted: bool,
    text: List[int],
    closedAt: int,
    ended: str,
    goals: List[Goal],
    missed: Set[int],
    typingUntil: int,
  }

  type Hold = Speaking | Until(int) | Released
  type Segment = { id: int, hold: Hold, endedAt: int }
  type Part = { segment: int, text: int }

  type Shown = { text: List[int], phase: str, targets: List[int] }
  type Job = { id: int, turn: int, target: int, text: List[int] }

  type Core = {
    now: int,
    turns: int,
    asked: int,
    spoken: int,
    targets: int,
    enabled: bool,
    available: bool,
    insists: bool,
    lines: List[Line],
    segments: List[Segment],
    parts: List[Part],
    grace: int,
    early: int,
    discarded: bool,
    composing: int,
    jobs: Set[Job],
    screen: int -> Shown,
    typing: Set[int],
    holding: Set[int],
  }

  pure val RUNNING = 2
  pure val WAITING = 1

  var c: Core

  var forbidden: Set[int]
  var typedLines: Set[int]
  var remembered: Set[str]

  pure def isAsked(g: Goal): bool = match g { | Asked(_) => true | _ => false }
  pure def isUnasked(g: Goal): bool = match g { | Unasked => true | _ => false }
  pure def isUndecided(g: Goal): bool = match g { | Unasked => true | Refused => true | _ => false }
  pure def isDone(g: Goal): bool = match g { | Done(_) => true | _ => false }
  pure def has(l: Line, p: (Goal) => bool): bool = l.goals.indices().exists(i => p(l.goals[i]))
  pure def each(l: Line, f: (Goal) => Goal): Line = { ...l, goals: l.goals.foldl([], (gs, g) => gs.append(f(g))) }

  pure def isDraft(l: Line): bool = l.closedAt == Never
  pure def asking(l: Line): bool = l.has(isAsked)
  pure def waits(l: Line): bool = not(l.isDraft()) and not(l.admitted) and not(l.asking()) and l.has(isUndecided)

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
    targets: l.goals.foldl([], (ts, g) => ts.append(match g {
      | Done(x) => if (held) Pending else x
      | Missed => Failed
      | Refused => if (l.isDraft()) Failed else Pending
      | _ => Pending
    })),
  }

  pure def untranslated(l: Line, most: int): Line = {
    ...l,
    goals: range(0, l.goals.length()).foldl([], (gs, k) =>
      gs.append(if (k < most and l.goals[k].isUnasked()) Done(SourceOnly) else l.goals[k])),
  }

  pure def failed(l: Line, most: int): Line = {
    val late = l.goals.indices().filter(k => k < most and l.goals[k].isUnasked())
    {
      ...l,
      goals: range(0, l.goals.length()).foldl([], (gs, k) => gs.append(if (late.contains(k)) Missed else l.goals[k])),
      missed: l.missed.union(late),
    }
  }

  pure def translating(s: Core): bool = s.enabled and s.available

  pure def request(s: Core, i: int, most: int): Core = {
    val l = s.lines[i]
    range(0, l.goals.length()).foldl(s, (r, k) =>
      if (k >= most or not(l.goals[k].isUnasked())) r
      else {
        val job = r.asked + 1
        val goal = Asked({ job: job, until: r.now + ANSWER, early: l.isDraft(), sure: not(l.hidden) })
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
      if (l.waits() and l.closedAt + WAIT <= s.now) l.endWaiting("expired") else l
    )),
  }

  pure def countIf(s: Core, p: (Line) => bool): int = s.lines.indices().filter(i => p(s.lines[i])).size()
  pure def running(s: Core): int = s.countIf(l => l.admitted and not(l.over()))

  pure def startClosed(s: Core): Core =
    range(0, s.lines.length()).foldl(s, (r, i) => {
      val l = r.lines[i]
      if (l.isDraft()) r
      else if (not(l.admitted) and (l.over() or r.running() >= RUNNING)) r
      else {
        val admitted = { ...l, admitted: true }.each(g => match g { | Refused => Done(Failed) | _ => g })
        { ...r, lines: r.lines.replaceAt(i, admitted) }.request(i, 9)
      }
    })

  pure def isOutdated(s: Core, l: Line): bool = l.outdated or l.askedOn != s.enabled

  pure def draftIndex(s: Core): Set[int] = s.lines.indices().filter(i => s.lines[i].isDraft())
  pure def only(s: Set[int]): int = s.fold(0, (_, k) => k)

  pure def startDraft(s: Core): Core =
    if (s.discarded or s.lines.indices().exists(i =>
      not(s.lines[i].isDraft()) and not(s.lines[i].admitted) and s.lines[i].asking())) s
    else s.draftIndex().fold(s, (r, i) => {
      val l = r.lines[i]
      val most = if (l.eager) 9 else 1
      val current = not(r.isOutdated(l))
      if (l.outdated)
        { ...r, lines: r.lines.replaceAt(i, if (r.translating()) l.failed(most) else l.untranslated(most)) }
      else if (not(l.askedOn) or (current and not(r.translating())))
        { ...r, lines: r.lines.replaceAt(i, l.untranslated(most)) }
      else if (current) r.request(i, most)
      else r
    })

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
    val shown = s.lines.indices().filter(i => not(s.lines[i].hidden))
      .fold(s.screen, (m, i) => m.put(s.lines[i].id, s.lines[i].view(s.isHeld(i))))
    val left = s.lines.indices().filter(i => s.isHeld(i) or not(s.lines[i].over()))
    val leaving = s.lines.indices().exclude(left).map(i => s.lines[i].id)
    {
      ...s,
      screen: shown,
      typing: s.typing.exclude(leaving),
      holding: s.parts.indices().map(i => s.parts[i].segment),
      lines: range(0, s.lines.length()).foldl([], (ls, i) => if (left.contains(i)) ls.append(s.lines[i]) else ls),
    }
  }

  pure def settle(s: Core): Core = { ...s, discarded: false }.expire().startClosed().startDraft().makeRoom().publish()

  pure def newGoals(s: Core, text: List[int]): List[Goal] =
    if (text == [Punctuation]) [] else range(0, s.targets).foldl([], (gs, _) => gs.append(Unasked))

  pure def writingEnds(s: Core): Core = { ...s, composing: Never, typing: s.typing.exclude(Set(Writing)) }

  pure def wantedAt(l: Line, k: int): int = match l.goals[k] { | Asked(x) => x.job | _ => Never }
  pure def wantedBy(l: Line): Set[int] = l.goals.indices().fold(Set(), (a, k) =>
    match l.goals[k] { | Asked(x) => a.union(Set(x.job)) | _ => a })
  pure def wanted(s: Core): Set[int] = s.lines.indices().fold(Set(), (a, i) => a.union(wantedBy(s.lines[i])))

  pure def keptBack(s: Core): Set[int] = s.lines.indices().filter(i => s.isHeld(i)).fold(Set(), (a, i) =>
    s.lines[i].goals.indices().fold(a, (b, k) =>
      match s.lines[i].goals[k] { | Done(x) => if (x > 0) b.union(Set(x)) else b | _ => b }))

  pure def opens(s: Core, hidden: bool): Core = {
    ...s,
    turns: s.turns + 1,
    lines: s.lines.append({
      id: s.turns + 1, typed: false, hidden: hidden, outdated: false, askedOn: s.enabled, eager: false, admitted: false,
      text: [], closedAt: Never, ended: "", goals: [], missed: Set(), typingUntil: Never,
    }),
  }

  pure def bare(text: List[int]): List[int] =
    text.foldl([], (ts, t) => ts.append(if (t > WithPeriod) t - WithPeriod else t))

  pure def revise(s: Core, text: List[int], onlyTheEnd: bool): Core =
    s.draftIndex().fold(s, (r, i) => {
      val l = r.lines[i]
      val same = if (onlyTheEnd) l.text.bare() == text.bare() else l.text == text
      val kept = same and not(r.isOutdated(l)) and l.goals.length() == r.newGoals(text).length()
      val settled = if (kept) l.each(g => if (l.text == text) g else match g {
          | Refused => Missed
          | Asked(x) => Asked({ ...x, sure: false })
          | _ => g
        })
        else { ...l, goals: r.newGoals(text), missed: Set(), eager: false }
      { ...r, lines: r.lines.replaceAt(i, { ...settled, text: text, outdated: false, askedOn: r.enabled }) }
    })

  pure def compose(s: Core, onlyTheEnd: bool): Core =
    s.revise(s.parts.foldl([], (ts, p) => ts.append(p.text)), onlyTheEnd)

  pure def withdrawDraft(s: Core): Core =
    { ...s, lines: s.lines.select(l => not(l.isDraft())) }

  pure def dropEarly(s: Core, segment: int): Core =
    if (s.early == segment) { ...s, early: Never, discarded: true }.withdrawDraft() else s

  pure def commit(s: Core): Core = {
    val r = s.compose(false).startDraft()
    val i = r.draftIndex().only()
    val l = { ...r.lines[i], closedAt: r.now }.each(g => match g { | Missed => Unasked | _ => g })
    {
      ...r,
      parts: [],
      lines: r.lines.replaceAt(i, if (r.translating()) l else l.untranslated(9)),
    }
  }

  pure def isHolding(s: Segment): bool = match s.hold { | Released => false | _ => true }

  pure def rest(s: Core): Core =
    if (s.parts == []) s
    else {
      val waits = s.segments.indices().exists(i => s.segments[i].isHolding())
      val i = s.draftIndex().only()
      val r = { ...s, lines: s.lines.replaceAt(i, { ...s.lines[i], eager: s.lines[i].eager or not(waits) }) }
        .startDraft()
      if (waits or s.grace != Never) r else r.commit()
    }

  action happens(after: Core, answered: Set[int]): bool = {
    val settled = settle(after)
    val held = c.keptBack()
    val dropped = held.exclude(settled.keptBack()).filter(x =>
      not(settled.screen.keys().exists(id => settled.screen.get(id).targets.indices().exists(k => settled.screen.get(id).targets[k] == x))))
    all {
      c' = settled,
      forbidden' = forbidden.union(c.wanted().exclude(settled.wanted()).exclude(answered)).union(dropped),
      typedLines' = typedLines,
      remembered' = remembered.union(if (dropped != Set()) Set("held answer dropped") else Set()),
    }
  }

  action init = all {
    nondet targets = Set(1, 2).oneOf()
    nondet insists = Set(true, false).oneOf()
    c' = {
      now: 0, turns: 0, asked: 0, spoken: 0, targets: targets, enabled: true, available: true, insists: insists,
      lines: [], segments: [], parts: [], grace: Never, early: Never, discarded: false,
      composing: Never, jobs: Set(), screen: Map(), typing: Set(), holding: Set(),
    },
    forbidden' = Set(),
    typedLines' = Set(),
    remembered' = Set(),
  }

  action typeLine(text: int): bool = {
    val s = c.writingEnds()
    val refused = text != Punctuation and s.translating() and s.countIf(waits) >= WAITING
    val id = s.turns + 1
    val line = {
      id: id, typed: true, hidden: false, outdated: false, askedOn: s.enabled, eager: true, admitted: false,
      text: [text], closedAt: s.now, ended: "", goals: s.newGoals([text]), missed: Set(),
      typingUntil: if (text == Punctuation) Never else s.now + SUBMITTED,
    }
    all {
      c' = settle(
        if (refused) s
        else {
          ...s,
          turns: id,
          typing: if (text == Punctuation) s.typing else s.typing.union(Set(id)),
          lines: s.lines.append(if (s.translating()) line else line.untranslated(9)),
        }),
      forbidden' = forbidden,
      typedLines' = if (refused) typedLines else typedLines.union(Set(id)),
      remembered' = remembered.union(if (refused) Set("refused") else Set()),
    }
  }

  action write(active: bool): bool = happens(
    if (active) { ...c, composing: c.now + COMPOSING, typing: c.typing.union(Set(Writing)) } else c.writingEnds(),
    Set())

  pure def speaker(s: Core): Set[int] = s.segments.indices().filter(i => s.segments[i].endedAt == Never)

  action begin: bool = all {
    c.speaker() == Set(),
    c.segments.length() < 2,
    happens({
      ...c,
      spoken: c.spoken + 1,
      segments: c.segments.append({ id: c.spoken + 1, hold: Speaking, endedAt: Never }),
    }, Set()),
  }

  action end: bool = all {
    c.speaker() != Set(),
    val i = c.speaker().only()
    val hold = if (c.segments[i].hold == Speaking) Until(c.now + PATIENCE) else c.segments[i].hold
    happens({
      ...c,
      segments: c.segments.replaceAt(i, { ...c.segments[i], hold: hold, endedAt: c.now }),
    }.rest(), Set()),
  }

  action guess(text: int): bool = all {
    c.speaker() != Set(),
    val id = c.segments[c.speaker().only()].id
    val s = c.dropEarly(id)
    happens(
      if (text == Punctuation or s.segments.length() != 1 or s.parts != [] or not(s.translating())) s
      else { ...s.opens(true), early: id }.revise([text], true),
      Set()),
  }

  action hear(text: int): bool = all {
    c.segments != [],
    val segment = c.segments[0]
    val released = { ...c, segments: c.segments.replaceAt(0, { ...segment, hold: Released }) }
    val adopts = c.parts == [] and c.early == segment.id
    val base = if (adopts) released else released.dropEarly(segment.id)
    val open = if (adopts) {
      val i = base.draftIndex().only()
      { ...base, early: Never, lines: base.lines.replaceAt(i, { ...base.lines[i], hidden: false }) }
    } else if (base.parts == []) base.opens(false) else base
    val until = segment.endedAt + GRACE
    val said = {
      ...open,
      parts: open.parts.append({ segment: segment.id, text: text }),
      grace: if (until > c.now) until else Never,
    }.compose(adopts).rest()
    all {
      segment.endedAt != Never,
      happens({ ...said, segments: said.segments.tail() }.rest(), Set()),
    }
  }

  action hearNothing: bool = all {
    c.segments != [],
    c.segments[0].endedAt != Never,
    val s = c.dropEarly(c.segments[0].id)
    happens({ ...s, segments: s.segments.tail() }.rest(), Set()),
  }

  pure def failing(l: Line, late: (int, int) => bool): Set[int] = l.goals.indices().filter(k =>
    match l.goals[k] { | Asked(x) => x.early and late(x.job, x.until) | _ => false })

  pure def afterEarly(l: Line): Goal = if (l.isDraft()) Missed else Unasked

  action answer(job: Job, ok: bool): bool = happens({
    ...c,
    jobs: c.jobs.exclude(Set(job)),
    lines: c.lines.foldl([], (ls, l) => ls.append({
      ...l,
      missed: if (ok) l.missed.exclude(l.goals.indices().filter(k => l.wantedAt(k) == job.id))
        else l.missed.union(l.failing((asked, _) => asked == job.id)),
    }.each(g => match g {
      | Asked(x) =>
          if (x.job != job.id) g
          else if (ok) Done(job.id)
          else if (x.early) (if (c.insists and x.sure) Refused else l.afterEarly())
          else Done(Failed)
      | _ => g
    }))),
  }, Set(job.id))

  pure def cancel(s: Core, typedToo: bool): Core = {
    ...s,
    parts: [], grace: Never, early: Never,
    lines: s.lines.select(l => (l.typed and not(typedToo)) or not(l.hidden)).foldl([], (ls, l) => ls.append(
      if (l.typed and not(typedToo)) l
      else {
        ...l,
        ended: "cancelled",
        goals: range(0, l.goals.length()).foldl([], (gs, k) => gs.append(match l.goals[k] {
          | Done(x) => if (s.screen.get(l.id).targets[k] == x) Done(x) else Done(Cancelled)
          | _ => Done(if (l.missed.contains(k)) Failed else Cancelled)
        })),
      })),
  }

  action changeLanguages: bool = happens({
    ...c.cancel(true),
    targets: 3 - c.targets,
    segments: c.segments.foldl([], (ss, x) => ss.append({ ...x, hold: Released })),
  }, Set())
  action clear: bool = happens({ ...c.writingEnds().cancel(true), segments: [] }, Set())
  action stop: bool = happens({ ...c.cancel(false), segments: [] }, Set())

  action switchTranslation(on: bool): bool = happens({ ...c, enabled: on }, Set())

  action replaceService(available: bool, insists: bool): bool = happens({
    ...c,
    available: available,
    insists: insists,
    lines: c.lines.foldl([], (ls, l) => {
      val dropped = {
        ...l,
        outdated: l.isDraft(),
        missed: l.missed.union(l.failing((_, _) => true)),
      }.each(g => match g {
        | Asked(x) => if (x.early) l.afterEarly() else Done(if (l.typed) Cancelled else Failed)
        | Refused => l.afterEarly()
        | _ => g
      })
      ls.append(if (available or l.isDraft()) dropped else dropped.untranslated(9))
    }),
  }, Set())

  action pass(time: int): bool = {
    val now = c.now + time
    val quiet = c.lines.indices().filter(i => c.lines[i].typingUntil != Never and c.lines[i].typingUntil <= now)
      .map(i => c.lines[i].id)
    def late(h: Hold): bool = match h { | Until(x) => x <= now | _ => false }
    val gaveUp = c.segments.indices().exists(i => late(c.segments[i].hold))
    val s = {
      ...c,
      now: now,
      composing: if (c.composing <= now) Never else c.composing,
      typing: c.typing.exclude(quiet).exclude(if (c.composing <= now) Set(Writing) else Set()),
      segments: c.segments.foldl([], (ss, x) => ss.append(if (late(x.hold)) { ...x, hold: Released } else x)),
      grace: if (gaveUp or c.grace <= now) Never else c.grace,
      lines: c.lines.foldl([], (ls, l) => ls.append({
        ...l,
        missed: l.missed.union(l.failing((_, until) => until <= now)),
      }.each(g => match g {
        | Asked(x) => if (x.until > now) g else if (x.early) l.afterEarly() else Done(Failed)
        | _ => g
      }))),
    }
    happens((if (gaveUp and s.early != Never) s.dropEarly(s.early) else s).rest(), Set())
  }

  action someoneTypes = { nondet text = 0.to(3).oneOf() typeLine(text) }
  action someoneWrites = { nondet active = Set(true, false).oneOf() write(active) }
  action recognitionGuesses = { nondet text = 0.to(2).oneOf() guess(text) }
  action recognitionHears = { nondet text = Set(1, 2, 11, 12).oneOf() hear(text) }
  action translatorAnswers = { nondet job = c.jobs.oneOf() nondet ok = Set(true, true, false).oneOf() answer(job, ok) }
  action userSwitches = { nondet on = Set(true, false).oneOf() switchTranslation(on) }
  action serviceChanges = {
    nondet available = Set(true, false).oneOf()
    nondet insists = Set(true, false).oneOf()
    replaceService(available, insists)
  }
  action timePasses = { nondet time = Set(1, 3, 4, 10, 30, 100, 120, 600).oneOf() pass(time) }
  action momentPasses = { nondet time = Set(1, 4).oneOf() pass(time) }

  action step = any {
    someoneTypes, someoneTypes, someoneWrites,
    begin, begin, end, end, recognitionGuesses, recognitionGuesses, recognitionHears, recognitionHears, hearNothing,
    translatorAnswers, translatorAnswers, translatorAnswers,
    timePasses, momentPasses, changeLanguages, clear, stop, userSwitches, serviceChanges,
  }

  action busyStep = any {
    someoneTypes, begin, begin, end, end, recognitionGuesses, recognitionHears, recognitionHears,
    translatorAnswers, momentPasses, momentPasses, timePasses, serviceChanges,
  }

  pure def results(s: Shown): Set[int] = s.targets.indices().map(k => s.targets[k])

  val noOldText = c.screen.keys().forall(id => c.screen.get(id).results().intersect(forbidden) == Set())

  val rightText = c.jobs.forall(j => c.lines.indices().forall(i =>
    (c.lines[i].id == j.turn and c.lines[i].wantedBy().contains(j.id)) implies c.lines[i].text.bare() == j.text.bare()))

  val nothingIsStuck = and {
    c.screen.keys().forall(id =>
      c.screen.get(id).phase == "closed" implies c.lines.indices().exists(i => c.lines[i].id == id)),
    c.lines.indices().forall(i => or {
      c.lines[i].isDraft(),
      c.lines[i].over(),
      c.lines[i].asking(),
      c.lines[i].waits() and c.lines[i].closedAt + WAIT > c.now,
    }),
  }

  val speechCloses = c.draftIndex() != Set() implies or {
    c.grace > c.now,
    c.segments.indices().exists(i => match c.segments[i].hold {
      | Speaking => true
      | Until(x) => x > c.now
      | Released => c.segments[i].id == c.early
    }),
  }

  val inOrder = typedLines.forall(b => typedLines.forall(a =>
    (a < b and c.screen.get(b).results().exists(x => x != Pending)) implies c.screen.get(a).finished()))

  val withinLimits = and {
    c.running() <= RUNNING,
    c.countIf(waits) <= WAITING,
    c.draftIndex().size() <= 1,
  }

  val signGoesOut = (c.lines == [] and c.composing == Never) implies c.typing == Set()

  val safe = and { noOldText, rightText, nothingIsStuck, speechCloses, inOrder, withinLimits, signGoesOut }

  val shown = c.screen.keys().map(id => c.screen.get(id))
  observation translated = shown.exists(s => s.phase == "complete" and s.results().exists(x => x > 0))
  observation inTwoLanguages = shown.exists(s => s.targets.length() == 2 and s.results().forall(x => x > 0))
  observation expired = shown.exists(s => s.phase == "expired")
  observation gaveWay = shown.exists(s => s.phase == "failed" and s.results() == Set(SourceOnly))
  observation refused = remembered.contains("refused")
  observation refusalWaits = c.lines.indices().exists(i => c.lines[i].waits() and c.lines[i].has(g => g == Refused))
  observation lateAnswer = forbidden.exists(d => not(c.jobs.exists(j => j.id == d)))
  observation heldBack = c.keptBack() != Set()
  observation heldAnswerDropped = remembered.contains("held answer dropped")
  observation earlyAnswerUsed = shown.exists(s => s.phase == "open" and s.results().exists(x => x > 0))
  observation speechResumed = shown.exists(s => s.text.length() == 2 and s.phase == "complete")
  observation secondLanguageEarly = c.lines.indices().exists(i => c.lines[i].isDraft() and c.lines[i].wantedBy().size() == 2)
  observation punctuationFinished = shown.exists(s => s.text == [Punctuation] and s.phase == "complete")
}
