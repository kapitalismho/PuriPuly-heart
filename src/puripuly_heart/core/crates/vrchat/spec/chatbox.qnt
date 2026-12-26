module chatbox {
  type Message = {
    turn: int,
    ordered: bool,
    finished: bool,
    pages: List[int],
    covers: int,
    expiresAt: int,
  }

  type Turn = {
    spoken: bool,
    withSource: bool,
    closed: bool,
    done: bool,
    held: List[Message],
    text: List[int],
    through: bool,
    failed: bool,
  }

  type Core = {
    now: int,
    turns: int -> Turn,
    withdrawn: Set[int],
    withSource: bool,
    notices: bool,
    closed: bool,
    newestAsked: int,
    showing: List[Message],
    pagesLeft: List[{ index: int, page: int }],
    waiting: List[Message],
    nextPageAt: int,
    shownTurn: int,
    shownCovers: int,
    shownPages: List[int],
    shownLast: int,
    typing: str -> int,
    dotsShown: bool,
    broken: str,
    attempts: int,
    sent: List[{ page: int, ok: bool, at: int }],
    dotted: List[{ on: bool, ok: bool }],
    pageTooEarly: bool,
    outdatedPageSent: bool,
    pageLost: bool,
    timerLate: bool,
  }

  pure val PAGE = 3000
  pure val WRITING = 3000
  pure val SUBMITTED = 10000
  pure val SPOKEN = 12000
  pure val TURNS = 4

  var c: Core
  var steps: int

  pure def works(s: Core): bool = s.broken == "none" or (s.broken == "first" and s.attempts > 0)

  pure def forget(s: Core): Core = { ...s, shownTurn: 0, shownCovers: 0, shownPages: [], shownLast: -1 }

  pure def upTo(pages: List[int], count: int): List[int] =
    if (pages.length() > count) pages.slice(0, count) else pages

  pure def known(s: Core, turn: int): bool = turn > 0 and not(s.withdrawn.contains(turn))

  pure def tried(s: Core, turn: int, ok: bool): Core =
    if (not(s.known(turn))) s
    else {
      val t = s.turns.get(turn)
      { ...s, turns: s.turns.set(turn, { ...t, through: true, failed: t.failed or (t.spoken and not(ok)) }) }
    }

  pure def turnPage(s: Core, first: bool): Core = {
    val message = s.showing[0]
    val due = s.pagesLeft[0]
    val ok = s.works()
    val pages =
      if (due.index == s.shownPages.length()) s.shownPages.append(if (ok) due.page else 0)
      else if (ok) s.shownPages.replaceAt(due.index, due.page)
      else s.shownPages
    val sent = {
      ...s.tried(message.turn, ok),
      attempts: s.attempts + 1,
      sent: s.sent.append({ page: due.page, ok: ok, at: s.now }),
      pagesLeft: s.pagesLeft.tail(),
      pageLost: s.pageLost or not(ok),
      showing: if (s.pagesLeft.length() == 1) [] else s.showing,
      nextPageAt: s.now + PAGE,
      pageTooEarly: s.pageTooEarly or (not(first) and s.now < s.nextPageAt),
      outdatedPageSent: s.outdatedPageSent or or {
        s.withdrawn.contains(message.turn),
        message.turn > 0 and not(s.turns.get(message.turn).text.indices().exists(i =>
          s.turns.get(message.turn).text[i] == due.page)),
      },
    }
    if (s.shownTurn == 0) sent
    else {
      ...sent,
      shownPages: if (ok) pages.upTo(message.pages.length()) else pages,
      shownLast: if (ok) due.index else s.shownLast,
    }
  }

  pure def begin(s: Core, message: Message): Core = {
    val key = if (message.ordered) message.turn else 0
    val same = if (key == 0 or key != s.shownTurn) { ...s.forget(), shownTurn: key } else s
    val base = if (same.shownCovers == message.covers) same
      else { ...same, shownCovers: message.covers, shownPages: [] }
    val count = message.pages.length()
    val changed = range(0, count).foldl([], (found, i) =>
      if (i >= base.shownPages.length() or base.shownPages[i] != message.pages[i])
        found.append({ index: i, page: message.pages[i] })
      else found)
    val left =
      if (changed.length() == 0 and base.shownLast >= count)
        [{ index: count - 1, page: message.pages[count - 1] }]
      else changed
    if (left.length() == 0) { ...base, shownPages: base.shownPages.upTo(count) }.tried(message.turn, true)
    else {
      val ready = { ...base, showing: [message], pagesLeft: left, pageLost: false }
      val first = left[0].index
      if (first == 0 or first < base.shownPages.length() or s.now >= s.nextPageAt) ready.turnPage(true) else ready
    }
  }

  pure def goOn(s: Core): Core =
    s.waiting.foldl(s, (r, _) =>
      if (r.showing.length() > 0 or r.waiting.length() == 0) r
      else {
        val message = r.waiting[0]
        val rest = { ...r, waiting: r.waiting.tail() }
        if (message.expiresAt >= 0 and r.now > message.expiresAt) rest.tried(message.turn, true) else rest.begin(message)
      })

  pure def queue(s: Core, message: Message): Core =
    if (s.showing.length() > 0) { ...s, waiting: s.waiting.append(message) } else s.begin(message).goOn()

  pure def drop(s: Core): Core = { ...s, showing: [], pagesLeft: [] }

  pure def takeBack(s: Core, message: Message): Core =
    if (message.turn == s.newestAsked or not(s.known(message.turn))) s
    else {
      val t = s.turns.get(message.turn)
      if (t.through) s
      else {
        val held = if (t.held.length() == 0) [message] else t.held
        { ...s, turns: s.turns.set(message.turn, { ...t, text: [], held: held }) }
      }
    }

  pure def takeOver(s: Core, message: Message): Core = {
    val asked = { ...s, newestAsked: message.turn }
    val places = asked.waiting.indices().filter(i => asked.waiting[i].ordered)
    val at = places.fold(asked.waiting.length(), (low, i) => if (i < low) i else low)
    val alone =
      if (places.size() == 0) asked
      else {
        ...asked,
        waiting: asked.waiting.slice(0, at).concat(asked.waiting.slice(at + 1, asked.waiting.length())),
      }.takeBack(asked.waiting[at])
    val current = alone.showing.length() > 0 and alone.showing[0].ordered
    val cleared =
      if (not(current)) alone
      else if (alone.showing[0].turn != message.turn and alone.showing[0].finished and s.now >= s.nextPageAt)
        alone.turnPage(false).drop()
      else alone.drop().takeBack(alone.showing[0])
    if (cleared.showing.length() > 0)
      { ...cleared, waiting: cleared.waiting.slice(0, at).append(message)
          .concat(cleared.waiting.slice(at, cleared.waiting.length())) }
    else cleared.queue(message)
  }

  pure def dot(s: Core, before: bool): Core = {
    val on = s.typing.keys().size() > 0
    if (on == before and on == s.dotsShown) s
    else {
      val ok = s.works()
      { ...s, attempts: s.attempts + 1, dotsShown: if (ok) on else s.dotsShown, dotted: s.dotted.append({ on: on, ok: ok }) }
    }
  }

  pure def because(s: Core, why: str, on: bool, until: int): Core = {
    val reasons = if (on) s.typing.put(why, until) else s.typing.keys().exclude(Set(why)).mapBy(k => s.typing.get(k))
    { ...s, typing: reasons }.dot(s.typing.keys().size() > 0)
  }

  pure def settled(t: Turn): bool = t.done and t.through and t.held.length() == 0

  pure def upNext(s: Core): int =
    range(1, s.turns.keys().size() + 1).foldl({ found: false, turn: 0 }, (r, i) =>
      if (r.found or not(s.known(i)) or s.turns.get(i).settled()) r
      else {
        val t = s.turns.get(i)
        val held = t.held.length() > 0
        if (t.closed or (held and i >= s.newestAsked)) { found: true, turn: if (held) i else 0 } else r
      }).turn

  pure def release(s: Core): Core =
    range(0, 2 * TURNS).foldl(s, (r, _) => {
      val id = r.upNext()
      if (r.closed or id == 0) r
      else {
        val t = r.turns.get(id)
        val message = { ...t.held[0], expiresAt: if (t.spoken) r.now + SPOKEN else -1 }
        val told = { ...r, turns: r.turns.set(id, {
          ...t,
          held: [],
          text: message.pages,
          through: (t.through and not(t.spoken)) or not(message.ordered),
          failed: false,
        }) }
        val after = if (message.ordered) told.takeOver(message) else told.queue(message)
        after.because("speech", false, -1)
      }
    })

  pure def earliest(s: Core): int = {
    val times = s.typing.keys().map(k => s.typing.get(k)).filter(t => t >= 0)
      .union(if (s.showing.length() > 0) Set(s.nextPageAt) else Set())
    times.fold(-1, (low, t) => if (low < 0 or t < low) t else low)
  }

  pure def alarm(s: Core): Core = {
    val kept = s.typing.keys().filter(k => s.typing.get(k) < 0 or s.now < s.typing.get(k))
    val calm = if (kept == s.typing.keys()) s else { ...s, typing: kept.mapBy(k => s.typing.get(k)) }.dot(true)
    if (calm.showing.length() > 0 and calm.now >= calm.nextPageAt) calm.turnPage(false).goOn().release() else calm.release()
  }

  pure def advance(s: Core, until: int): Core =
    range(0, 14).foldl(s, (r, _) => {
      val at = r.earliest()
      if (at >= 0 and at <= until) { ...r, now: if (at > r.now) at else r.now }.alarm() else r
    })

  pure def fresh(s: Core, broken: str): Core = { ...s, broken: broken, attempts: 0, sent: [], dotted: [] }

  action happens(after: Core): bool = all {
    c' = after,
    steps' = steps + 1,
  }

  action init = all {
    c' = {
      now: 0, turns: Map(), withdrawn: Set(), withSource: false, notices: true, closed: false, newestAsked: 0,
      showing: [], pagesLeft: [], waiting: [], nextPageAt: 0, shownTurn: 0, shownCovers: 0, shownPages: [], shownLast: -1,
      typing: Map(), dotsShown: false, broken: "none", attempts: 0, sent: [], dotted: [],
      pageTooEarly: false, outdatedPageSent: false, pageLost: false, timerLate: false,
    },
    steps' = 0,
  }

  action lineBegins = {
    nondet spoken = Set(true, false).oneOf()
    nondet open = Set(true, false).oneOf()
    all {
      not(c.closed),
      c.turns.keys().size() < TURNS,
      val turn = {
        spoken: spoken, withSource: c.withSource, closed: not(spoken and open), done: false,
        held: [], text: [], through: false, failed: false,
      }
      happens({ ...c.fresh("none"), turns: c.turns.put(c.turns.keys().size() + 1, turn) }.release()),
    }
  }

  pure def TEXTS: Set[List[int]] = Set([1], [1, 2], [1, 2, 3], [1, 4], [4, 2, 5])

  pure def tell(s: Core, id: int, message: Message, done: bool): Core = {
    val before = s.turns.get(id)
    val turn = { ...before, closed: before.closed or done, done: done }
    val empty = message.pages.length() == 0
    val held = not(empty) and (before.failed or before.text != message.pages)
    def ends(m) = if (m.turn == id and message.finished) { ...m, finished: true } else m
    val told = { ...s, turns: s.turns.set(id, {
      ...turn,
      held: if (held) [message] else [],
      through: before.through or (empty and done),
    }) }
    val marked =
      if (held or empty) told
      else {
        ...told,
        showing: told.showing.foldl([], (l, m) => l.append(ends(m))),
        waiting: told.waiting.foldl([], (l, m) => l.append(ends(m))),
      }
    marked.release()
  }

  pure def said(s: Core, id: int, pages: List[int], done: bool, original: bool): Core = {
    val spoken = s.turns.get(id).spoken
    s.tell(id, {
      turn: id, ordered: spoken or not(original), finished: done or not(spoken), pages: pages,
      covers: if (not(spoken)) 0 else if (original) 2 else 1, expiresAt: -1,
    }, done)
  }

  pure def unsettled(s: Core): Set[int] =
    s.turns.keys().exclude(s.withdrawn).filter(k => not(s.turns.get(k).done))

  action translationComes = {
    nondet id = c.unsettled().oneOf()
    nondet text = TEXTS.oneOf()
    nondet last = Set(true, false).oneOf()
    nondet broken = Set("none", "none", "first", "all").oneOf()
    all {
      not(c.closed),
      c.waiting.length() < 4,
      val turn = c.turns.get(id)
      val pages = text.foldl([], (l, n) => l.append(id * 10 + n))
      happens(c.fresh(broken).said(id, if (turn.withSource) pages.append(900 + id) else pages, last, false)),
    }
  }

  action originalIsShown = {
    nondet id = c.unsettled().filter(k => c.turns.get(k).text == [] and c.turns.get(k).held.length() == 0).oneOf()
    nondet broken = Set("none", "first", "all").oneOf()
    all {
      not(c.closed),
      c.waiting.length() < 4,
      happens(c.fresh(broken).said(id, [900 + id], true, true)),
    }
  }

  action lineEnds = {
    nondet id = c.unsettled().oneOf()
    nondet cancelled = Set(true, false).oneOf()
    nondet broken = Set("none", "first", "all").oneOf()
    all {
      not(c.closed),
      c.waiting.length() < 4,
      cancelled or not(c.turns.get(id).closed),
      val s = c.fresh(broken)
      val turn = s.turns.get(id)
      val nothing = { turn: id, ordered: true, finished: true, pages: [], covers: 0, expiresAt: -1 }
      happens(
        if (cancelled) s.tell(id, nothing, true)
        else { ...s, turns: s.turns.set(id, { ...turn, closed: true, held: [] }) }.release()),
    }
  }

  action lineIsWithdrawn = {
    nondet id = c.turns.keys().oneOf()
    nondet broken = Set("none", "first", "all").oneOf()
    val s = c.fresh(broken)
    val without = {
      ...s,
      withdrawn: s.withdrawn.union(Set(id)),
      waiting: s.waiting.select(m => m.turn != id),
    }
    all {
      not(c.closed),
      happens(
        if (c.showing.length() > 0 and c.showing[0].turn == id) without.drop().forget().goOn().release() else without.release()),
    }
  }

  action userChangesSettings = {
    nondet original = Set(true, false).oneOf()
    nondet notices = Set(true, false).oneOf()
    happens({ ...c.fresh("none"), withSource: original, notices: notices })
  }

  action noticeComes = {
    nondet pages = Set([801], [801, 802, 803]).oneOf()
    nondet broken = Set("none", "first", "all").oneOf()
    val s = c.fresh(broken)
    val message = { turn: 0, ordered: false, finished: true, pages: pages, covers: 0, expiresAt: -1 }
    all {
      c.waiting.length() < 4,
      happens(if (c.closed or not(c.notices)) s else s.queue(message)),
    }
  }

  action greetingComes = {
    nondet broken = Set("none", "first").oneOf()
    val s = c.fresh(broken)
    happens(
      if (c.closed or not(c.notices)) s
      else { ...s, attempts: 1, sent: [{ page: 700, ok: s.works(), at: s.now }] })
  }

  action dotsAreAsked = {
    nondet why = Set("input", "submitted", "speech").oneOf()
    nondet on = Set(true, true, false).oneOf()
    nondet broken = Set("none", "none", "first").oneOf()
    val until = if (why == "input") c.now + WRITING else if (why == "submitted") c.now + SUBMITTED else -1
    happens(if (c.closed) c.fresh(broken) else c.fresh(broken).because(why, on, until))
  }

  action dotsAreCleared = {
    nondet broken = Set("none", "first").oneOf()
    happens(if (c.closed) c.fresh(broken) else { ...c.fresh(broken), typing: Map() }.dot(c.dotsShown))
  }

  action timePasses = {
    nondet milliseconds = Set(500, 1000, 2500, 3000, 6000, 13000).oneOf()
    nondet broken = Set("none", "none", "first", "all").oneOf()
    val until = c.now + milliseconds
    happens({ ...c.fresh(broken).advance(until), now: until, timerLate: false })
  }

  action timerIsLate = {
    nondet milliseconds = Set(500, 3000).oneOf()
    happens({ ...c.fresh("none"), now: c.now + milliseconds, timerLate: true })
  }

  action programEnds = {
    nondet rarely = 1.to(6).oneOf()
    all {
      rarely == 1,
      happens(
        if (c.closed) c.fresh("none")
        else { ...{ ...c.fresh("none"), typing: Map() }.dot(c.dotsShown).drop(), waiting: [], closed: true }),
    }
  }

  action step = any {
    lineBegins, translationComes, originalIsShown, lineEnds, lineIsWithdrawn, userChangesSettings, noticeComes,
    greetingComes, dotsAreAsked, dotsAreCleared, timePasses, timerIsLate, programEnds,
  }

  action busyStep = any { lineBegins, translationComes, lineEnds, noticeComes, timePasses, timerIsLate }

  action shortStep = all { steps < 5, c.turns.keys().size() < 3, c.now < 7000, step }
  val nothingStale = not(c.outdatedPageSent)
  val pagesCanBeRead = not(c.pageTooEarly)
  val queueMoves = and {
    c.showing.length() == 0 iff c.pagesLeft.length() == 0,
    c.showing.length() == 0 implies c.waiting.length() == 0,
    c.showing.length() > 0 implies c.timerLate or c.nextPageAt > c.now,
  }
  val oneOrderedMessage = c.showing.concat(c.waiting).select(m => m.ordered).length() <= 1
  val dotsEnd = c.typing.keys().forall(k => c.timerLate or k == "speech" or c.typing.get(k) > c.now)
  val dotsFollow = (c.dotted.length() > 0 and c.dotted[c.dotted.length() - 1].ok)
    implies c.dotsShown == (c.typing.keys().size() > 0)
  val closedIsSilent = c.closed implies c.showing.length() == 0 and c.waiting.length() == 0 and c.typing.keys().size() == 0
  val newestStands = (c.showing.length() == 0 and c.shownTurn > 0) implies
    or { c.pageLost, c.withdrawn.contains(c.shownTurn), c.closed, c.shownPages == c.turns.get(c.shownTurn).text }

  val nobodyIsPassedOver = c.closed or c.upNext() == 0
  val nobodyIsLost = c.closed or c.turns.keys().exclude(c.withdrawn).forall(k => {
    val t = c.turns.get(k)
    (t.done and not(t.settled())) implies or {
      t.held.length() > 0,
      c.showing.concat(c.waiting).select(m => m.turn == k).length() > 0,
    }
  })
  val onlyTheUnfinishedHoldUp = c.closed or c.turns.keys().exclude(c.withdrawn).forall(k =>
    c.turns.get(k).held.length() > 0 implies or {
      not(c.turns.get(k).closed) and k < c.newestAsked,
      c.turns.keys().exclude(c.withdrawn).exists(i =>
        i < k and c.turns.get(i).closed and not(c.turns.get(i).settled())),
    })

  val safe = and {
    nobodyIsPassedOver, nobodyIsLost, onlyTheUnfinishedHoldUp,
    nothingStale, pagesCanBeRead, queueMoves, oneOrderedMessage, dotsEnd, dotsFollow, closedIsSilent, newestStands,
  }

  pure def owner(page: int): int = if (page >= 700) 0 else page / 10
  val overtookWithDuePage = c.sent.length() == 2 and owner(c.sent[0].page) > 0 and owner(c.sent[1].page) > owner(c.sent[0].page)
  val revisedMiddle = c.sent.length() == 1 and c.shownTurn > 0 and c.shownLast > 0 and c.pagesLeft.length() > 0
  val repeatedAfterFailure = c.shownPages.indices().exists(i => c.shownPages[i] == 0)
  val waitingBehindNotice = c.waiting.length() > 0 and c.showing[0].turn == 0
  val expiredWhileWaiting = c.now > SPOKEN and c.waiting.length() > 1
  val dotsLost = c.dotsShown != (c.typing.keys().size() > 0)
  val twoAtOnce = c.turns.keys().exists(k => c.turns.keys().exists(i => i < k and
    c.sent.indices().exists(a => c.sent.indices().exists(b => a < b and owner(c.sent[a].page) == i and owner(c.sent[b].page) == k))))
  val lateAfterNewer = c.turns.keys().size() > 1 and c.shownTurn == 1 and c.shownPages.length() > 0
    and c.turns.get(2).spoken and c.turns.get(2).settled() and c.turns.get(2).text != []
  val heldUp = c.turns.keys().exists(k => c.turns.get(k).held.length() > 0)
}
