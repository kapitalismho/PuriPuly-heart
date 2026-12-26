module peer {
  type Memory = { piece: int, version: int, text: List[int], at: int, result: int, target: int }
  type Told = { text: List[int], result: int }
  type Shown = { text: List[int], result: int, preview: bool }
  type Line = { id: int, text: List[int], result: int }
  type Request = { id: int, piece: int, kind: str, text: List[int], context: List[Told] }

  type Hearing = {
    id: int,
    speech: int,
    started: int,
    check: int,
    text: List[int],
    checked: int,
    previewed: int,
    pending: List[int],
    context: List[Memory],
    remembers: bool,
    shown: bool,
    over: bool,
  }

  type Piece = {
    id: int,
    speech: int,
    text: List[int],
    version: int,
    accepted: int,
    context: List[Memory],
    remembers: bool,
    closedAt: int,
    after: int,
    absorbs: Set[int],
    replaces: Set[int],
    needs: Set[int],
    result: int,
    shown: bool,
    whole: bool,
    over: bool,
    orphaned: bool,
    settled: bool,
    outcome: List[Told],
  }

  type Job = {
    id: int,
    piece: int,
    kind: str,
    version: int,
    text: List[int],
    context: List[Told],
    absorbs: Set[int],
    until: int,
  }

  type Speech = { id: int, ended: bool }
  type Family = { labels: List[int], translated: bool, leaving: int -> bool, outdated: Set[int] }

  type Core = {
    now: int,
    ids: int,
    asked: int,
    spoken: int,
    corrects: bool,
    target: int,
    enabled: bool,
    available: bool,
    speeches: List[Speech],
    hearings: List[Hearing],
    left: int -> int,
    pieces: List[Piece],
    families: int -> Family,
    last: int,
    memory: List[Memory],
    jobs: List[Job],
    screen: int -> Shown,
    lines: List[Line],
    open: Set[Request],
  }

  pure val None = 0
  pure val Failed = -1
  pure val Expired = -2
  pure val SourceOnly = -3
  pure val Cancelled = -4
  pure val Never = -1

  pure val Long = 1000
  pure val Finished = 10000

  pure val SLOTS = 2
  pure val HEARINGS = 2
  pure val MEMORIES = 4
  pure val WINDOW = 600
  pure val FIRST = 50
  pure val AGAIN = 40
  pure val GAP = 15
  pure val ANSWER = 300

  var c: Core

  var asks: int -> { piece: int, text: List[int] }
  var stopped: Set[int]
  var read: Set[int]
  var departed: Set[int]
  var said: Set[int]

  pure def each(l: List[a], f: (a) => b): List[b] = l.foldl([], (r, x) => r.append(f(x)))
  pure def any_(l: List[a], p: (a) => bool): bool = l.foldl(false, (r, x) => r or p(x))
  pure def every(l: List[a], p: (a) => bool): bool = l.foldl(true, (r, x) => r and p(x))
  pure def gather(l: List[a], f: (a) => List[b]): List[b] = l.foldl([], (r, x) => r.concat(f(x)))
  pure def eachMemory(l: List[Memory], f: (Memory) => Memory): List[Memory] = l.foldl([], (r, x) => r.append(f(x)))
  pure def newest(l: List[a], most: int): List[a] =
    if (l.length() > most) l.slice(l.length() - most, l.length()) else l

  pure def word(w: int): int = w % Long
  pure def speechOf(w: int): int = word(w) / 10
  pure def isLong(text: List[int]): bool = text.any_(w => w % Finished >= Long)
  pure def isFinished(text: List[int]): bool = text[text.length() - 1] >= Finished

  pure def finals(s: Core): List[Job] = s.jobs.select(j => j.kind != "preview")
  pure def translating(s: Core): bool = s.enabled and s.available
  pure def isAsked(j: Job): bool = j.id != None
  pure def running(s: Core): int = s.jobs.select(isAsked).length()
  pure def told(s: Core, context: List[Memory]): List[Told] =
    context.each(m => { text: m.text, result: if (m.target == s.target) m.result else None })

  pure def forget(s: Core, which: (int) => bool): Core = {
    pure def cleared(context: List[Memory]): List[Memory] =
      context.eachMemory(m => if (which(m.piece)) { ...m, result: None } else m)
    {
      ...s,
      hearings: s.hearings.each(h => { ...h, context: cleared(h.context) }),
      pieces: s.pieces.each(p => { ...p, context: cleared(p.context) }),
    }
  }

  pure def recent(s: Core, without: int): List[Memory] =
    s.memory.select(m => s.now - m.at < WINDOW and m.piece != without)

  pure def frozen(s: Core, context: List[Memory], remembers: bool, id: int): List[Memory] =
    if (remembers) context.eachMemory(m => if (s.now - m.at >= WINDOW) { ...m, result: None } else m)
    else s.recent(id)

  pure def recall(p: Piece): Memory =
    { piece: p.id, version: p.version, text: p.text, at: p.closedAt, result: None, target: None }

  pure def familyLives(s: Core, speech: int): bool = {
    val shown = s.pieces.select(p => p.speech == speech and p.shown)
    val leaving = s.families.get(speech).leaving
    or {
      shown == [] and leaving.keys() == Set(),
      shown.any_(p => not(p.over)),
      leaving.keys().exists(id => not(leaving.get(id))),
    }
  }

  pure def gone(s: Core, p: Piece): bool =
    s.corrects and (p.orphaned or p.over or not(s.familyLives(p.speech)))

  pure def find(s: Core, id: int): List[Piece] = s.pieces.select(p => p.id == id)
  pure def change(s: Core, id: int, f: (Piece) => Piece): Core =
    { ...s, pieces: s.pieces.each(p => if (p.id == id) f(p) else p) }

  pure def recorded(lines: List[Line], line: Line, after: int): List[Line] =
    if (lines.any_(l => l.id == line.id)) lines.each(l => if (l.id == line.id) line else l)
    else if (lines.any_(l => l.id == after)) lines.gather(l => if (l.id == after) [l, line] else [l])
    else lines.append(line)

  pure def isOver(p: Piece): bool = p.settled and (p.outcome != [] or p.replaces == Set())

  pure def awaitsCorrection(s: Core, i: int): bool = s.corrects and s.pieces.indices().exists(k => and {
    k <= i,
    s.pieces[k].speech == s.pieces[i].speech,
    s.pieces[k].accepted < s.pieces[k].version,
  })

  pure def shutsGate(s: Core, i: int): bool =
    not(s.pieces[i].isOver()) or (s.pieces[i].outcome != [] and s.awaitsCorrection(i))

  pure def publish(s: Core): Core = {
    val open = s.pieces.indices().filter(i => s.shutsGate(i))
    val until = open.fold(s.pieces.length(), (a, b) => if (a < b) a else b)
    range(0, until).foldl(s, (r, i) => {
      val p = r.pieces[i]
      if (p.outcome == []) r
      else {
        val kept = r.lines.select(l => not(p.replaces.contains(l.id)))
        val line = { id: p.id, text: p.outcome[0].text, result: p.outcome[0].result }
        val overlapping = kept.select(l => l.id != p.id and l.text.words().intersect(line.text.words()) != Set())
        {
          ...r,
          families:
            if (not(r.families.keys().contains(p.speech))) r.families
            else {
              val family = r.families.get(p.speech)
              val old = family.outdated.filter(id => not(p.isToldAs(id)))
              r.families.set(p.speech, { ...family, outdated: old.union(overlapping.each(l => l.id).words()) })
            },
          lines: kept.recorded(line, p.after),
          pieces: r.pieces.replaceAt(i, { ...p, outcome: [], replaces: Set() }),
        }
      }
    })
  }

  pure def leave(s: Core, id: int): Core = {
    ...s,
    families: s.families.keys().mapBy(speech => {
      val family = s.families.get(speech)
      if (family.leaving.keys().contains(id)) { ...family, leaving: family.leaving.set(id, true) } else family
    }),
  }

  pure def isLeaving(s: Core, id: int): bool =
    s.families.keys().exists(speech => s.families.get(speech).leaving.keys().contains(id))

  pure def accept(s: Core, job: Job, result: int): Core = {
    val known = s.find(job.piece)
    if (known == [] or job.version < known[0].accepted) s
    else {
      val p = known[0]
      val lost = s.gone(p)
      val shown = {
        ...p,
        settled: true, accepted: job.version, whole: false,
        over: p.over and lost,
        shown: p.shown or not(lost),
        result: if (lost) p.result else result,
        outcome: [{ text: job.text, result: result }],
      }
      val memory = s.memory.each(m =>
        if (result > 0 and m.piece == p.id and m.version == job.version and job.version == p.version)
          { ...m, result: result, target: s.target }
        else m)
      val answered = { ...s, memory: memory }.change(p.id, _ => shown)
      if (lost) answered.publish()
      else {
        val leaving = job.absorbs.filter(id => s.isLeaving(id))
        val left = leaving.fold(answered, (r, id) => r.leave(id))
        val piece = { text: job.text, result: if (result > 0) result else None, preview: false }
        {
          ...left,
          screen: s.screen.keys().exclude(job.absorbs.union(Set(p.id)))
            .mapBy(id => s.screen.get(id)).put(p.id, piece),
          pieces: left.pieces.each(other =>
            if (other.id != p.id and other.needs.intersect(leaving) != Set()) { ...other, orphaned: true } else other),
        }.publish()
      }
    }
  }

  pure def ask(s: Core, id: int, kind: str, corrects: bool): Core = {
    val p = s.find(id)[0]
    val job = {
      id: None, piece: id, kind: kind, version: p.version, text: p.text, context: s.told(p.context),
      absorbs: p.absorbs, until: Never,
    }
    val r = if (s.corrects) { ...s, jobs: s.jobs.select(j => j.piece != id) } else s
    val translated = s.translating() and (not(corrects) or s.families.get(p.speech).translated)
    if (translated) { ...r, jobs: r.jobs.append(job) } else r.accept(job, SourceOnly)
  }

  pure def checkPreviews(s: Core): Core =
    range(0, s.hearings.length()).foldl(s, (r, i) => {
      val h = r.hearings[i]
      val due = h.check <= r.now
      val count = h.text.length()
      val grown = due and r.translating() and count > h.checked and count > h.previewed
      val checked = {
        ...h,
        check: if (due) r.now + AGAIN else h.check,
        pending: if (grown) h.text else h.pending,
        checked: if (grown) count else h.checked,
        previewed: if (grown) count else h.previewed,
      }
      val busy = r.jobs.any_(j => j.piece == h.id)
      if (busy or not(r.translating()) or checked.pending == [])
        { ...r, hearings: r.hearings.replaceAt(i, checked) }
      else {
        val context = r.frozen(h.context, h.remembers, h.id)
        {
          ...r,
          hearings: r.hearings.replaceAt(i, { ...checked, pending: [], context: context, remembers: true }),
          jobs: r.jobs.append({
            id: None, piece: h.id, kind: "preview", version: 0, text: checked.pending, context: r.told(context),
            absorbs: Set(), until: Never,
          }),
        }
      }
    })

  pure def start(s: Core): Core =
    range(0, s.jobs.length()).foldl(s, (r, i) => {
      val j = r.jobs[i]
      if (j.isAsked() or r.running() >= SLOTS) r
      else {
        ...r,
        asked: r.asked + 1,
        jobs: r.jobs.replaceAt(i, { ...j, id: r.asked + 1, until: r.now + ANSWER }),
      }
    })

  pure def settle(s: Core): Core = {
    val r = s.checkPreviews().start()
    val open = r.jobs.select(isAsked).each(j =>
      { id: j.id, piece: if (j.kind == "preview") None else j.piece, kind: j.kind, text: j.text, context: j.context })
    { ...r, open: open.foldl(Set(), (a, x) => a.union(Set(x))) }
  }

  pure def known(s: Core, before: int -> { piece: int, text: List[int] }): int -> { piece: int, text: List[int] } =
    s.open.fold(before, (a, x) => a.put(x.id, { piece: x.piece, text: x.text }))

  action happens(after: Core, answered: Set[int]): bool = {
    val settled = settle(after)
    all {
      c' = settled,
      asks' = settled.known(asks),
      stopped' = stopped.union(c.open.map(x => x.id).exclude(settled.open.map(x => x.id)).exclude(answered)),
      read' = read,
      departed' = departed,
      said' = said.union(settled.lines.gather(l => l.text).words()).union(c.cutOff(settled)),
    }
  }

  pure def cutOff(before: Core, after: Core): Set[int] = {
    val speeches = before.families.keys().filter(x => before.isRepaired(x) and not(after.families.keys().contains(x)))
    before.pieces.select(p => speeches.contains(p.speech)).gather(p => p.text).words()
  }

  action init = all {
    nondet corrects = Set(true, false).oneOf()
    c' = {
      now: 0, ids: 0, asked: 0, spoken: 0, corrects: corrects, target: 1, enabled: true, available: true,
      speeches: [], hearings: [], left: Map(), pieces: [], families: Map(), last: None, memory: [], jobs: [],
      screen: Map(), lines: [], open: Set(),
    },
    asks' = Map(),
    stopped' = Set(),
    read' = Set(),
    departed' = Set(),
    said' = Set(),
  }

  action begin: bool = all {
    c.speeches.length() < 3,
    c.speeches.every(x => x.ended),
    happens({ ...c, spoken: c.spoken + 1, speeches: c.speeches.append({ id: c.spoken + 1, ended: false }) }, Set()),
  }

  action end: bool = all {
    c.speeches.any_(x => not(x.ended)),
    happens({ ...c, speeches: c.speeches.each(x => { ...x, ended: true }) }, Set()),
  }

  pure def spokenWords(s: Core, speech: int, count: int): List[int] =
    range(1, count + 1).foldl([], (r, k) => r.append(speech * 10 + k))

  pure def wordsOf(s: Core): int = if (s.corrects) 3 else 2

  pure def leftBy(s: Core, speech: int): Set[int] =
    if (s.left.keys().contains(speech)) Set(s.left.get(speech)) else Set()

  pure def nameFor(s: Core, speech: int): int = s.leftBy(speech).fold(s.ids + 1, (_, id) => id)

  pure def keepLeft(s: Core, which: (int) => bool): int -> int =
    s.left.keys().filter(which).mapBy(speech => s.left.get(speech))

  action guess(speech: int, count: int): bool = {
    val text = c.spokenWords(speech, count)
    val known = c.hearings.any_(h => h.speech == speech)
    happens(
      if (not(c.translating()) or (not(known) and (count == 0 or c.hearings.length() >= HEARINGS))) c
      else if (not(known)) {
        ...c,
        ids: if (c.leftBy(speech) == Set()) c.ids + 1 else c.ids,
        hearings: c.hearings.append({
          id: c.nameFor(speech), speech: speech, started: c.now, check: c.now + FIRST, text: text, checked: 0, previewed: 0,
          pending: [], context: [], remembers: false, shown: false, over: false,
        }),
      } else {
        ...c,
        hearings: c.hearings.each(h =>
          if (h.speech != speech) h
          else if (count == 0) { ...h, text: [], pending: [] }
          else { ...h, text: text }),
        jobs: c.jobs.select(j => count > 0 or c.hearings.every(h => h.speech != speech or h.id != j.piece)),
      },
      Set())
  }

  pure def groups(words: List[int], labels: List[int]): List[List[int]] =
    words.foldl({ found: [], speaker: None }, (r, w) => {
      val speaker = labels[word(w) % 10 - 1]
      if (r.found == [] or (speaker != None and r.speaker != None and speaker != r.speaker))
        { found: r.found.append([w]), speaker: speaker }
      else {
        found: r.found.replaceAt(r.found.length() - 1, r.found[r.found.length() - 1].append(w)),
        speaker: if (r.speaker == None) speaker else r.speaker,
      }
    }).found

  pure def heard(s: Core, speech: int): List[Hearing] = s.hearings.select(h => h.speech == speech)

  pure def without(s: Core, speech: int): Core = {
    ...s,
    speeches: s.speeches.tail(),
    left: s.keepLeft(x => x != speech),
    hearings: s.hearings.select(h => h.speech != speech),
    jobs: s.jobs.select(j => s.heard(speech).every(h => h.id != j.piece)),
  }

  pure def admit(s: Core, given: Piece, started: int): Core = {
    val last = s.find(s.last)
    val near = not(s.corrects) and last != [] and started != Never and started - last[0].closedAt <= GAP
    val open = near and not(last[0].text.isFinished())
    val joins = open and not(last[0].text.concat(given.text).isLong())
    val memories = s.recent(given.id)
    val follows = and {
      open,
      not(joins),
      memories != [],
      memories[memories.length() - 1].piece == s.last,
    }
    val continued =
      if (not(follows) or last[0].whole) memories
      else memories.replaceAt(memories.length() - 1, { ...memories[memories.length() - 1], result: None })
    val p =
      if (joins) {
        ...last[0],
        text: last[0].text.concat(given.text),
        absorbs: last[0].absorbs.union(Set(given.id)),
      } else if (follows) { ...given, context: continued, remembers: true }
      else given
    val kind = if (joins) "repair" else if (follows) "continuation" else "final"
    val context = if (follows) continued else s.frozen(p.context, p.remembers, p.id)
    val admitted = {
      ...p,
      closedAt: s.now, version: p.version + 1, needs: Set(), orphaned: false, context: context, remembers: true,
    }
    val r = s.forget(id => id == p.id)
    {
      ...r,
      last: p.id,
      memory: r.memory.select(m => m.piece != p.id).append(admitted.recall()).newest(MEMORIES),
      pieces: r.pieces.select(x => x.id != p.id).append(admitted),
    }.ask(p.id, kind, false)
  }

  pure def newPiece(id: int, speech: int, text: List[int]): Piece = {
    id: id, speech: speech, text: text, version: 0, accepted: 0, context: [], remembers: false, closedAt: Never,
    after: None, absorbs: Set(), replaces: Set(), needs: Set(), result: None, shown: false, whole: false, over: false,
    orphaned: false, settled: false, outcome: [],
  }

  pure def hide(s: Core, speech: int): Core = {
    val hidden = s.heard(speech).each(h => h.id).words().union(s.leftBy(speech))
    { ...s.without(speech), screen: s.screen.keys().exclude(hidden).mapBy(id => s.screen.get(id)) }
  }

  pure def withoutTranslation(s: Core, speech: int, text: List[int]): Core = {
    val id = s.ids + 1
    val piece = {
      ...newPiece(id, speech, text),
      closedAt: s.now, shown: true, settled: true, result: SourceOnly, outcome: [{ text: text, result: SourceOnly }],
    }
    val r = s.hide(speech)
    {
      ...r,
      ids: id,
      last: None,
      pieces: r.pieces.append(piece),
      screen: r.screen.put(id, { text: text, result: None, preview: false }),
    }.publish()
  }

  action close(ending: int, labels: List[int]): bool = all {
    c.speeches != [],
    val speech = c.speeches[0]
    val words = c.spokenWords(speech.id, c.wordsOf())
    val end = words.length() - 1
    val text = words.replaceAt(end, words[end] + (if (c.corrects) Finished else ending))
    val hearing = c.heard(speech.id)
    val found = if (c.corrects) groups(text, labels) else [text]
    val s = {
      ...c.without(speech.id),
      families: if (c.corrects) c.families.put(speech.id, { labels: labels, translated: c.enabled, leaving: Map(), outdated: Set() })
        else c.families,
    }
    val plain = not(c.corrects or c.translating())
    all {
      speech.ended,
      happens(if (plain) c.withoutTranslation(speech.id, text) else range(0, found.length()).foldl(s, (r, i) =>
        if (i == 0 and hearing != []) {
          val h = hearing[0]
          r.admit({
            ...newPiece(h.id, speech.id, found[0]),
            context: h.context, remembers: h.remembers, over: h.over,
            shown: h.shown or c.leftBy(speech.id) != Set(),
          }, h.started)
        } else {
          val left = if (i == 0) c.leftBy(speech.id) else Set()
          val id = left.fold(r.ids + 1, (_, x) => x)
          { ...r, ids: if (left == Set()) id else r.ids }.admit({ ...newPiece(id, speech.id, found[i]), shown: left != Set() }, Never)
        }), Set()),
    }
  }

  action closeEmpty: bool = all {
    c.speeches != [],
    val speech = c.speeches[0]
    all { speech.ended, happens(if (c.heard(speech.id) == []) c.without(speech.id) else c.hide(speech.id), Set()) }
  }

  pure def alive(p: Piece): bool = if (p.shown) not(p.over) else not(p.orphaned)

  pure def regroup(old: List[Piece], labels: List[int]): List[List[int]] = {
    val runs = old.foldl({ found: [], open: [] }, (r, p) =>
      if (p.alive()) { ...r, open: r.open.concat(p.text) }
      else { found: (if (r.open == []) r.found else r.found.concat(groups(r.open, labels))).append(p.text), open: [] })
    if (runs.open == []) runs.found else runs.found.concat(groups(runs.open, labels))
  }

  pure def words(text: List[int]): Set[int] = text.indices().map(i => text[i])
  pure def ids(l: List[Piece]): Set[int] = l.indices().map(i => l[i].id)

  type Repair = { core: Core, used: Set[int], done: List[Piece], memories: List[Memory], changed: List[int] }

  pure def repaired(s: Core, speech: int, labels: List[int]): Core = {
    val old = s.pieces.select(p => p.speech == speech)
    val family = s.families.get(speech)
    val found = regroup(old, labels)
    pure def exact(text: List[int]): List[Piece] = old.select(p => p.text == text)
    val same = found.gather(exact).ids()
    val plan = found.foldl({ core: s, used: same, names: [] }, (r, text) => {
      val overlapping = old.select(p => p.text.words().intersect(text.words()) != Set())
      val free = overlapping.select(p => not(r.used.contains(p.id)))
      if (exact(text) != []) { ...r, names: r.names.append(exact(text)[0].id) }
      else if (free != []) { ...r, used: r.used.union(Set(free[0].id)), names: r.names.append(free[0].id) }
      else {
        val id = r.core.ids + 1
        { ...r, core: { ...r.core, ids: id }, names: r.names.append(id) }
      }
    })
    val kept = plan.names.words()
    val result: Repair = range(0, found.length()).foldl(
      { core: plan.core, used: kept, done: [], memories: [], changed: [] },
      (r, i) => {
        val text = found[i]
        val id = plan.names[i]
        val overlapping = old.select(p => p.text.words().intersect(text.words()) != Set())
        val before = if (r.done == []) None else r.done[r.done.length() - 1].id
        val known = old.select(p => p.id == id)
        val base = if (known != []) known[0]
          else { ...newPiece(id, speech, text), closedAt: overlapping[0].closedAt, after: overlapping[0].after }
        val placed = if (base.after == None) base else { ...base, after: before }
        if (exact(text) != []) {
          val memory = s.memory.select(m => m.piece == id)
          {
            ...r,
            done: r.done.append(placed),
            memories: r.memories.append(if (memory == []) placed.recall() else memory[0]),
          }
        } else {
          val original = if (known != []) known[0].context else overlapping[0].context
          val context = original.select(m => not(old.ids().contains(m.piece))).concat(r.memories.gather(m => {
            val frozen = original.select(x => x.piece == m.piece and x.version == m.version)
            if (frozen != []) [frozen[0]] else if (r.changed.any_(x => x == m.piece)) [m] else []
          })).newest(MEMORIES)
          val removed = overlapping.select(p => not(kept.contains(p.id)))
          val needed = overlapping.foldl(Set(), (a, p) =>
            a.union(Set(p.id)).union(if (p.shown) Set() else p.needs))
          val replaced = removed.foldl(Set(), (a, p) => a.union(Set(p.id)).union(p.replaces))
          val absorbed = removed.foldl(replaced, (a, p) => a.union(p.absorbs))
          val piece = {
            ...placed,
            text: text, version: base.version + 1, orphaned: false, after: before,
            context: s.frozen(context, true, id),
            needs: needed.exclude(Set(id)),
            replaces: base.replaces.union(replaced).exclude(Set(id)),
            absorbs: base.absorbs.union(absorbed).exclude(Set(id)),
          }
          {
            ...r,
            done: r.done.append(piece),
            memories: r.memories.append(piece.recall()),
            changed: r.changed.append(id),
          }
        }
      })
    val members = old.ids()
    val leaving = old.select(p => p.shown and not(kept.contains(p.id)))
      .foldl(family.leaving, (m, p) => m.put(p.id, p.over))
    val first = s.memory.indices().filter(i => members.contains(s.memory[i].piece))
      .fold(s.memory.length(), (a, b) => if (a < b) a else b)
    val memory =
      if (result.changed == [] or first == s.memory.length()) s.memory
      else s.memory.slice(0, first).concat(result.memories)
        .concat(s.memory.slice(first, s.memory.length()).select(m => not(members.contains(m.piece))))
        .newest(MEMORIES)
    val pieces = s.pieces.foldl([], (r, p) =>
      if (p.speech != speech) r.append(p) else if (p.id == old[0].id) r.concat(result.done) else r)
    val forgotten = members.filter(id => not(kept.contains(id)) or result.changed.any_(x => x == id))
    val r = {
      ...plan.core,
      pieces: pieces,
      memory: memory,
      last: if (members.contains(s.last)) result.done[result.done.length() - 1].id else s.last,
      families: s.families.set(speech, { ...family, leaving: leaving }),
      jobs: s.jobs.select(j => not(members.contains(j.piece)) or kept.contains(j.piece)),
    }.forget(id => forgotten.contains(id))
    result.changed.foldl(r, (x, id) => x.ask(id, "repair", true)).publish()
  }

  action correct(speech: int, labels: List[int]): bool = {
    val family = c.families.get(speech)
    val s = { ...c, families: c.families.set(speech, { ...family, labels: labels }) }
    happens(
      if (family.labels == labels or not(c.familyLives(speech))) s else s.repaired(speech, labels),
      Set())
  }

  action seenWhole(piece: int): bool = {
    val result = c.screen.get(piece).result
    all {
      c' = {
        ...c.change(piece, p => { ...p, whole: p.shown and p.result == result }),
        hearings: c.hearings,
      },
      read' = read.union(Set(result)),
      asks' = asks,
      stopped' = stopped,
      departed' = departed,
      said' = said,
    }
  }

  action seenOver(piece: int): bool = {
    val left = c.left.keys().exists(speech => c.left.get(speech) == piece)
    val renamed = left and c.hearings.any_(h => h.id == piece)
    val s = {
      ...c.leave(piece),
      ids: if (renamed) c.ids + 1 else c.ids,
      left: c.keepLeft(speech => c.left.get(speech) != piece),
      screen: c.screen.keys().exclude(Set(piece)).mapBy(id => c.screen.get(id)),
      hearings: c.hearings.each(h =>
        if (h.id != piece) h else if (renamed) { ...h, id: c.ids + 1 } else { ...h, over: true }),
      jobs: c.jobs.each(j => if (renamed and j.piece == piece) { ...j, piece: c.ids + 1 } else j),
      pieces: c.pieces.each(p =>
        if (p.id == piece) { ...p, over: true, whole: false }
        else if (p.needs.contains(piece)) { ...p, orphaned: true }
        else p),
    }
    val settled = settle(s)
    all {
      c' = settled,
      asks' = settled.known(asks),
      stopped' = stopped,
      read' = read,
      departed' = departed.union(Set(piece)),
      said' = said,
    }
  }

  pure def previewed(s: Core, job: Job): Core = {
    val shown = s.hearings.any_(h => h.id == job.piece and not(s.corrects and h.over))
    if (not(shown)) s
    else {
      ...s,
      left: s.keepLeft(speech => s.left.get(speech) != job.piece),
      hearings: s.hearings.each(h => if (h.id == job.piece) { ...h, shown: true, over: false } else h),
      screen: s.screen.put(job.piece, { text: job.text, result: job.id, preview: true }),
    }
  }

  action answer(id: int, ok: bool): bool = {
    val job = c.jobs.select(j => j.id == id)[0]
    val s = { ...c, jobs: c.jobs.select(j => j.id != id) }
    happens(
      if (job.kind != "preview") s.accept(job, if (ok) id else Failed)
      else if (ok) s.previewed(job)
      else s,
      Set(id))
  }

  pure def isRepaired(s: Core, speech: int): bool =
    s.pieces.indices().exists(i => s.pieces[i].speech == speech and
      s.jobs.indices().exists(k => s.jobs[k].kind == "repair" and s.jobs[k].piece == s.pieces[i].id))

  pure def isToldAs(p: Piece, id: int): bool = id == p.id or p.replaces.contains(id)

  pure def toldWords(lines: List[Line]): Set[int] = lines.gather(l => l.text).words()

  pure def untold(p: Piece, lines: List[Line]): List[List[int]] = {
    val known = lines.toldWords()
    p.text.foldl({ found: [], open: [] }, (r, w) =>
      if (not(known.contains(w))) { ...r, open: r.open.append(w) }
      else { found: if (r.open == []) r.found else r.found.append(r.open), open: [] })
      .closeRun()
  }

  pure def closeRun(r: { found: List[List[int]], open: List[int] }): List[List[int]] =
    if (r.open == []) r.found else r.found.append(r.open)

  pure def outdatedLines(s: Core): Set[int] =
    s.families.keys().fold(Set(), (r, x) => r.union(s.families.get(x).outdated))

  pure def brokenOff(s: Core): Core = {
    val old = s.families.keys().filter(x => s.isRepaired(x)).map(x => s.families.get(x).outdated).flatten()
    val current = s.lines.select(l => not(old.contains(l.id)))
    val held = s.pieces.foldl({ lines: current, pieces: [] }, (r, p) =>
      if (p.outcome == [] or not(s.corrects and s.isRepaired(p.speech))) { ...r, pieces: r.pieces.append(p) }
      else {
        val text = p.outcome[0].text
        val fits = r.lines.indices().forall(i =>
          if (p.isToldAs(r.lines[i].id)) r.lines[i].text.words().subseteq(text.words())
          else r.lines[i].text.words().intersect(text.words()) == Set())
        if (not(fits)) { ...r, pieces: r.pieces.append({ ...p, outcome: [] }) }
        else {
          lines: r.lines.select(l => not(p.isToldAs(l.id)))
            .append({ id: p.id, text: text, result: p.outcome[0].result }),
          pieces: r.pieces.append(p),
        }
      })
    val whole = held.pieces.foldl({ ids: s.ids, lines: held.lines, pieces: [] }, (r, p) =>
      if (not(s.corrects and s.isRepaired(p.speech))) { ...r, pieces: r.pieces.append(p) }
      else {
        val parts = p.untold(held.lines).foldl({ ids: r.ids, lines: r.lines, pieces: [] }, (x, text) => {
          val used = x.lines.indices().exists(i => x.lines[i].id == p.id)
          val id = if (used) x.ids + 1 else p.id
          {
            ids: if (used) id else x.ids,
            lines: x.lines.append({ id: id, text: text, result: Cancelled }),
            pieces: x.pieces.append({
              ...p, id: id, text: text, replaces: Set(), outcome: [{ text: text, result: Cancelled }],
            }),
          }
        })
        val first = if (p.outcome == []) None else word(p.outcome[0].text[0])
        val before = parts.pieces.select(x => p.outcome == [] or word(x.text[0]) < first)
        val behind = parts.pieces.select(x => p.outcome != [] and word(x.text[0]) > first)
        { ...parts, pieces: r.pieces.concat(before).concat(if (p.outcome == []) [] else [p]).concat(behind) }
      })
    val placed = whole.pieces.each(p =>
      if (p.outcome == [] or not(s.corrects and s.isRepaired(p.speech))) p
      else {
        val before = whole.lines.select(l =>
          speechOf(l.text[0]) == p.speech and word(l.text[0]) < word(p.outcome[0].text[0]))
        { ...p, after: before.foldl({ id: None, word: Never }, (r, l) =>
          if (word(l.text[0]) > r.word) { id: l.id, word: word(l.text[0]) } else r).id }
      })
    {
      ...s,
      ids: whole.ids,
      pieces: placed,
      lines: s.lines.select(l => not(old.contains(l.id)) or whole.lines.indices().exists(i => whole.lines[i].id == l.id)),
    }
  }

  pure def cancel(s: Core): Core = {
    val left = s.brokenOff()
    val settled = left.pieces.each(p =>
      { ...p, settled: true, accepted: p.version, replaces: if (p.outcome == []) Set() else p.replaces })
    val ended = { ...left, pieces: settled }.publish()
    {
      ...ended,
      hearings: [], left: Map(), pieces: [], families: Map(), last: None, jobs: [],
    }
  }

  action stop: bool = happens({ ...c.cancel(), speeches: [], memory: [] }, Set())
  action clear: bool = happens({ ...c.cancel(), speeches: [], memory: [], screen: Map() }, Set())

  action changeLanguages: bool = {
    val shown = c.hearings.select(h => h.shown and not(h.over))
    val left = shown.foldl(c.left, (m, h) => m.put(h.speech, h.id))
    happens({ ...c.cancel(), left: left, target: 3 - c.target }, Set())
  }

  action switchTranslation: bool =
    happens({ ...c.forget(_ => true), enabled: not(c.enabled), memory: [] }, Set())

  action replaceService(available: bool): bool = {
    val left = c.finals()
    val asked = { ...c, available: available, jobs: left.each(j => { ...j, id: None, until: Never }) }
    val s = if (available) asked else left.foldl({ ...asked, jobs: [] }, (r, j) => r.accept(j, SourceOnly))
    happens(s, Set())
  }

  action pass(time: int): bool = {
    val now = c.now + time
    val late = c.jobs.select(j => j.isAsked() and j.until <= now)
    val s = { ...c, now: now, jobs: c.jobs.select(j => not(j.isAsked()) or j.until > now) }
    happens(late.foldl(s, (r, j) => if (j.kind == "preview") r else r.accept(j, Expired)), Set())
  }

  pure val Labels = Set([1, 1, 1], [1, 1, 2], [1, 2, 2], [1, 2, 3], [2, 2, 2], [0, 0, 1], [0, 1, 2], [1, 0, 2], [0, 0, 0])

  action recognitionGuesses = all {
    c.speeches != [],
    nondet speech = c.speeches.indices().map(i => c.speeches[i].id).oneOf()
    nondet count = 0.to(2).oneOf()
    guess(speech, count)
  }
  action recognitionHears = {
    nondet ending = Set(0, 0, Long, Finished).oneOf()
    nondet labels = Labels.oneOf()
    close(ending, labels)
  }
  action speakersChange = all {
    c.families.keys() != Set(),
    nondet speech = c.families.keys().oneOf()
    nondet labels = Labels.oneOf()
    correct(speech, labels)
  }
  action captionsRead = all {
    val readable = c.screen.keys().filter(id => c.screen.get(id).result > 0)
    all { readable != Set(), nondet piece = readable.oneOf() seenWhole(piece) },
  }
  action captionsLeave = all {
    c.screen.keys() != Set(),
    nondet piece = c.screen.keys().oneOf()
    seenOver(piece)
  }
  action translatorAnswers = {
    val open = c.open.map(x => x.id)
    all { open != Set(), nondet id = open.oneOf() nondet ok = Set(1, 2, 3, 4).oneOf() answer(id, ok != 1) }
  }
  action serviceChanges = { nondet available = Set(true, false).oneOf() replaceService(available) }
  action timePasses = { nondet time = Set(1, 5, 15, 16, 40, 50, 300, 600).oneOf() pass(time) }
  action momentPasses = { nondet time = Set(1, 5, 50).oneOf() pass(time) }

  action step = any {
    begin, begin, end, end, recognitionGuesses, recognitionGuesses, recognitionHears, recognitionHears, closeEmpty,
    speakersChange, speakersChange, captionsRead, captionsLeave,
    translatorAnswers, translatorAnswers, translatorAnswers,
    timePasses, momentPasses, stop, clear, switchTranslation, changeLanguages, serviceChanges,
  }

  action busyStep = any {
    begin, end, recognitionGuesses, recognitionGuesses, recognitionHears, recognitionHears,
    speakersChange, speakersChange, captionsRead, captionsLeave,
    translatorAnswers, translatorAnswers, momentPasses, momentPasses,
  }

  action changingStep = any {
    begin, end, recognitionGuesses, recognitionHears, recognitionHears, speakersChange, speakersChange, captionsLeave,
    translatorAnswers, translatorAnswers, momentPasses, switchTranslation, changeLanguages, serviceChanges,
  }

  val inOrder = c.lines.indices().forall(i => i == 0 or word(c.lines[i - 1].text[0]) <= word(c.lines[i].text[0]))

  val saidOnce = {
    val old = c.outdatedLines()
    val spoken = c.lines.select(l => not(old.contains(l.id))).gather(l => l.text)
    val missing = said.union(c.pieces.gather(p => p.text).words()).exclude(spoken.words())
    and {
      spoken.length() == spoken.words().size(),
      old.forall(id => c.pieces.indices().exists(i =>
        c.pieces[i].isToldAs(id) and (c.pieces[i].accepted < c.pieces[i].version or c.pieces[i].outcome != []))),
      missing.forall(w => c.pieces.indices().exists(i => and {
        c.pieces[i].text.words().contains(w),
        not(c.pieces[i].settled) or c.pieces[i].accepted < c.pieces[i].version or c.pieces[i].outcome != [],
      })),
    }
  }

  pure def fits(known: int -> { piece: int, text: List[int] }, id: int, shown: Told): bool =
    shown.result <= 0 or known.get(shown.result) == { piece: id, text: shown.text }

  val rightPiece = and {
    c.screen.keys().forall(id => {
      val shown = c.screen.get(id)
      asks.fits(if (shown.preview) None else id, { text: shown.text, result: shown.result })
    }),
    c.lines.every(l => asks.fits(l.id, { text: l.text, result: l.result })),
  }

  val noOldText = and {
    c.screen.keys().forall(id => not(stopped.contains(c.screen.get(id).result))),
    c.lines.every(l => not(stopped.contains(l.result))),
  }

  val onlyReadContext = c.jobs.every(j => and {
    j.context.select(m => m.result < 0 or stopped.contains(m.result)) == [],
    j.kind == "continuation" implies {
      val before = j.context[j.context.length() - 1].result
      before == None or read.contains(before)
    },
  })

  val everyPieceEnds = and {
    c.pieces.every(p => p.settled or c.finals().any_(j => j.piece == p.id)),
    c.jobs.every(j => if (j.isAsked()) j.until > c.now else c.running() == SLOTS),
  }

  val gateOpens = c.pieces.indices().forall(i =>
    c.pieces[i].outcome == [] or c.pieces.indices().exists(k => k <= i and c.shutsGate(k)))

  val withinLimits = c.running() <= SLOTS and c.hearings.length() <= HEARINGS

  val staysAway = c.corrects implies c.screen.keys().intersect(departed) == Set()

  val safe = and {
    inOrder, saidOnce, rightPiece, noOldText, onlyReadContext, everyPieceEnds, gateOpens, withinLimits, staysAway,
  }

  observation translated = c.lines.any_(l => l.result > 0)
  observation gateHolds = c.pieces.any_(p => p.outcome != [])
  observation joined = c.lines.any_(l => not(c.corrects) and l.text.length() == 4)
  observation split = c.corrects and c.lines.length() > c.families.keys().size() and c.lines.length() > 1
  observation continuedAfterReading = c.jobs.any_(j =>
    j.kind == "continuation" and j.context[j.context.length() - 1].result > 0)
  observation continuedUnread = c.jobs.any_(j =>
    j.kind == "continuation" and j.context[j.context.length() - 1].result == None)
  observation shownEarly = c.screen.keys().exists(id => c.screen.get(id).preview)
  observation waited = c.jobs.any_(j => not(j.isAsked()))
  observation expired = c.lines.any_(l => l.result == Expired)
  observation lateAnswer = stopped != Set()
  observation keptAway = c.lines.any_(l => l.result > 0 and departed.contains(l.id))
  observation leftBehind = c.left != Map()
  observation cutOffWords = c.lines.any_(l => l.result == Cancelled)
  observation cutOffBetweenLines = c.lines.indices().exists(i => and {
    c.lines[i].result == Cancelled,
    i > 0 and speechOf(c.lines[i - 1].text[0]) == speechOf(c.lines[i].text[0]) and c.lines[i - 1].result > 0,
  })
  observation middleCorrected = c.pieces.length() >= 3 and c.corrects and c.lines.length() >= 3
}
