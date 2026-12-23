module captions {
  const STAYS: int
  const LONGEST_WAIT: int
  const UPPER_STAYS: int
  const READING: int
  const LINES: int
  const PIECES: int
  const PASSING_TIMES: Set[int]

  pure val VISIBLE = 2
  pure val NEVER = -1

  // One place on the screen: a line of the user, or one part of the other side's piece.
  type Slot = {
    part: int, position: int, order: int, waits: bool, since: int,
    appearance: int, changed: int, upperSince: int, readUntil: int,
  }

  type Caption = {
    id: int, own: bool, words: str,
    version: int, parts: int, early: bool, frozen: str, stopped: bool, pushedOut: bool,
    slots: List[Slot], departed: Set[int], nextPart: int,
    guides: Set[str], asked: Set[str],
  }

  type Block = {
    id: int, part: int, primary: int, secondary: int, primaryGuide: bool, secondaryGuide: bool,
    roomBelow: bool, leavesAt: int, appearance: int,
  }
  type Picture = { blocks: List[Block], lower: bool }

  type Core = {
    now: int,
    captions: List[Caption],
    gone: Set[int],
    returning: Set[int],
    orders: int,
    appearances: int,
    showTranslation: bool,
    showOriginal: bool,
    picture: Picture,
    sent: Picture,
    sentWhole: Set[int],
    applied: Set[int],
    answered: bool,
    sentAt: int,
    told: int -> str,
  }

  type Known = { own: bool, words: str, early: bool, frozen: bool, closed: bool }

  var c: Core
  var known: int -> Known
  var versions: int
  var refused: Set[int]
  var absorbed: Set[int]

  pure def numbered(l: List[a]): Set[int] = l.indices()
  pure def at(s: Core, id: int): Set[Caption] = numbered(s.captions).map(i => s.captions[i]).filter(x => x.id == id)
  pure def holds(s: Core, id: int): bool = s.at(id) != Set()

  pure def change(s: Core, f: (Caption) => Caption): Core =
    { ...s, captions: s.captions.foldl([], (l, x) => l.append(f(x))) }

  pure def changeSlots(s: Core, f: (Caption, Slot) => Slot): Core =
    s.change(x => { ...x, slots: x.slots.foldl([], (l, y) => l.append(f(x, y))) })

  pure def primaryOf(x: Caption, y: Slot): int = if (x.own) x.id * 10 else x.version * 10 + y.position
  pure def secondaryOf(s: Core, x: Caption, y: Slot): int =
    if (x.own) { if (x.words == "translated" and s.showTranslation) x.id * 10 + 1 else 0 }
    else if (s.showOriginal and y.position == 0) x.version * 10 + 9 else 0

  pure def roomBelow(s: Core, x: Caption, y: Slot): bool =
    if (not(x.own) or x.words == "translated") s.secondaryOf(x, y) != 0
    else s.showTranslation and (x.words != "untranslated" or not(x.guides.contains("source")))

  // Leaving.

  pure def told(s: Core, id: int, what: str): Core = { ...s, told: s.told.put(id, what) }

  pure def without(s: Core, id: int): Core =
    { ...s, captions: s.captions.select(x => x.id != id), gone: s.gone.union(Set(id)) }

  pure def leavesForGood(s: Core, x: Caption): Core =
    if (x.own) s.without(x.id) else s.without(x.id).told(x.id, "over")

  pure def slotLeaves(s: Core, id: int, part: int, expired: bool): Core =
    s.at(id).fold(s, (r, x) =>
      if (not(x.slots.numbered().exists(i => x.slots[i].part == part))) r
      else {
        val left = x.slots.select(y => y.part != part)
        val leaving = x.slots.select(y => y.part == part)[0]
        val pushed = x.pushedOut or not(expired)
        val remains = left.numbered().exists(i =>
          not(left[i].waits) or not(expired and x.frozen == "may return"))
        val after = { ...x, slots: left, pushedOut: pushed, departed: x.departed.union(Set(leaving.position)) }
        if (remains) r.change(z => if (z.id == id) after else z)
        else {
          val gone = r.leavesForGood(x)
          if (expired and x.frozen == "may return" and not(pushed))
            { ...gone, returning: gone.returning.union(Set(id)) }
          else gone
        }
      })

  pure def places(s: Core): List[{ id: int, slot: Slot }] =
    s.captions.foldl([], (l, x) => x.slots.foldl(l, (m, y) => m.append({ id: x.id, slot: y })))

  pure def expire(s: Core): Core =
    s.places().select(p => not(p.slot.waits) and p.slot.changed + STAYS <= s.now)
      .foldl(s, (r, p) => r.slotLeaves(p.id, p.slot.part, true))

  pure def dropStopped(s: Core): Core =
    s.captions.select(x => x.stopped).foldl(s, (r, x) => {
      val left = x.slots.select(y => not(y.waits))
      if (left.length() == 0) r.leavesForGood(x)
      else r.change(z => if (z.id == x.id) { ...x, slots: left } else z)
    })

  // Coming.

  pure def onScreen(s: Core): List[Block] =
    s.picture.blocks.select(b => s.at(b.id).exists(x => x.slots.numbered().exists(i => x.slots[i].part == b.part)))

  pure def waiting(s: Core): List[{ id: int, slot: Slot }] =
    s.captions.select(x => x.frozen == "").foldl([], (l, x) =>
      x.slots.select(y => y.waits).foldl(l, (m, y) => m.append({ id: x.id, slot: y })))

  pure def earliest(l: List[{ id: int, slot: Slot }]): { id: int, slot: Slot } =
    l.foldl(l[0], (best, p) => if (p.slot.order < best.slot.order) p else best)

  pure def comesAt(s: Core): int = {
    val p = s.waiting().earliest()
    val screen = s.onScreen()
    if (screen.length() < VISIBLE) s.now
    else {
      val upper = screen[0]
      val until = s.at(upper.id).fold(NEVER, (_, x) =>
        x.slots.select(y => y.part == upper.part)[0].readUntil)
      if (until == NEVER) s.now else if (until < p.slot.since + LONGEST_WAIT) until else p.slot.since + LONGEST_WAIT
    }
  }

  pure def isDue(s: Core): bool = s.waiting().length() > 0 and s.comesAt() <= s.now

  pure def letOneCome(s: Core): Core = {
    val p = s.waiting().earliest()
    s.changeSlots((x, y) => if (x.id == p.id and y.part == p.slot.part) { ...y, waits: false } else y)
  }

  pure def displace(s: Core): Core = {
    val ready = s.places().select(p => not(p.slot.waits))
    ready.select(p => ready.numbered().filter(i => ready[i].slot.order > p.slot.order).size() >= VISIBLE)
      .foldl(s, (r, p) => r.slotLeaves(p.id, p.slot.part, false))
  }

  pure def inOrder(l: List[{ id: int, slot: Slot }]): List[{ id: int, slot: Slot }] =
    l.foldl([], (sorted, p) => sorted.select(q => q.slot.order < p.slot.order).append(p)
      .concat(sorted.select(q => q.slot.order > p.slot.order)))

  pure def givePlaces(s: Core): Core =
    s.places().select(p => not(p.slot.waits) and p.slot.appearance == 0).inOrder().foldl(s, (r, p) => {
      ...r.changeSlots((x, y) =>
        if (x.id == p.id and y.part == p.slot.part) { ...y, appearance: r.appearances + 1 } else y),
      appearances: r.appearances + 1,
    })

  pure def upperPiece(s: Core, blocks: List[Block]): Set[{ id: int, part: int }] = {
    val pieces = blocks.select(b => b.primary >= 1000)
    if (blocks.length() < VISIBLE or pieces.length() == 0) Set() else Set({ id: pieces[0].id, part: pieces[0].part })
  }

  pure def draw(s: Core): Core = {
    val before = s.picture.blocks
    val timed = s.changeSlots((x, y) => {
      val same = before.numbered().exists(i => and {
        before[i].id == x.id, before[i].part == y.part,
        before[i].primary == primaryOf(x, y), before[i].secondary == s.secondaryOf(x, y),
      })
      if (y.waits or same) y else { ...y, changed: s.now }
    })
    def blockOf(x, y) = {
      id: x.id, part: y.part, primary: primaryOf(x, y), secondary: s.secondaryOf(x, y),
      primaryGuide: x.guides.contains("source"),
      secondaryGuide: x.guides.contains("translation") and s.secondaryOf(x, y) != 0,
      roomBelow: s.roomBelow(x, y), leavesAt: y.changed + STAYS, appearance: y.appearance,
    }
    val drawn = timed.captions.foldl([], (l, x) =>
      x.slots.select(y => not(y.waits)).foldl(l, (m, y) => m.append(blockOf(x, y))))
    val blocks =
      if (drawn.length() == 2 and drawn[0].appearance > drawn[1].appearance) [drawn[1], drawn[0]] else drawn
    val upperBefore = s.upperPiece(before)
    val upper = s.upperPiece(blocks)
    val protected = timed.changeSlots((x, y) =>
      if (upper != Set({ id: x.id, part: y.part })) { ...y, upperSince: NEVER, readUntil: NEVER }
      else {
        val stays = upperBefore == upper and y.upperSince != NEVER
        val since = if (stays) y.upperSince else s.now
        val read = y.changed + READING
        { ...y, upperSince: since, readUntil: if (read > since + UPPER_STAYS) read else since + UPPER_STAYS }
      })
    val asked = protected.change(x =>
      if (not(x.own)) x
      else { ...x, asked: x.asked.union(Set("source")).union(if (s.secondaryOf(x, x.slots[0]) != 0) Set("translation") else Set()) })
    def place(b) = { id: b.id, part: b.part }
    val lower =
      if (blocks.length() != 1 or before.length() == 0) false
      else if (before.length() == 2) place(before[1]) == place(blocks[0])
      else s.picture.lower and place(before[0]) == place(blocks[0])
    { ...asked, picture: { blocks: blocks, lower: lower } }
  }

  pure def arrange(s: Core, admits: bool): Core = {
    val ready = s.dropStopped().expire()
    (if (admits and ready.isDue()) ready.letOneCome() else ready).displace().givePlaces().draw()
  }

  // What the screen shows whole, and what the renderer has confirmed.

  pure def whole(s: Core): Set[Caption] =
    s.captions.numbered().map(i => s.captions[i]).filter(x => and {
      not(x.own), not(x.early),
      0.to(x.parts - 1).forall(position => s.picture.blocks.numbered().exists(i =>
        s.picture.blocks[i].id == x.id and s.picture.blocks[i].primary == x.version * 10 + position)),
    })

  pure def tellWhatIsSeen(s: Core): Core = {
    val seen = s.whole().filter(x => s.applied.contains(x.version)).map(x => x.id)
    val lost = s.told.keys().filter(id => s.told.get(id) == "whole" and not(id.in(seen)))
    {
      ...s,
      told: s.told.keys().union(seen).mapBy(id =>
        if (id.in(seen)) "whole" else if (id.in(lost)) "partly" else s.told.get(id)),
    }
  }

  pure def send(s: Core): Core =
    if (not(s.answered) or s.sent == s.picture) s
    else { ...s, sent: s.picture, sentWhole: s.whole().map(x => x.version), answered: false, sentAt: s.now }

  pure def settle(s: Core, admits: bool): Core =
    0.to(3 * PIECES).fold(s.arrange(admits), (r, _) => if (r.isDue()) r.arrange(true) else r).tellWhatIsSeen().send()

  // The other side's pieces.

  pure def newSlot(part: int, position: int, order: int, now: int): Slot = {
    part: part, position: position, order: order, waits: true, since: now,
    appearance: 0, changed: NEVER, upperSince: NEVER, readUntil: NEVER,
  }

  pure def cutAgain(s: Core, x: Caption, parts: int): { slots: List[Slot], departed: Set[int], orders: int, nextPart: int } = {
    val kept = x.slots.select(y => y.position < parts)
    val departed = x.departed.union(x.slots.numbered().map(i => x.slots[i].position).filter(p => p >= parts))
    range(0, parts).foldl({ slots: kept, departed: departed, orders: s.orders, nextPart: x.nextPart }, (r, position) =>
      if (departed.contains(position) or kept.numbered().exists(i => kept[i].position == position)) r
      else {
        ...r,
        slots: r.slots.append(newSlot(r.nextPart, position, r.orders + 1, s.now)),
        orders: r.orders + 1, nextPart: r.nextPart + 1,
      })
  }

  type Told = { id: int, version: int, parts: int, early: bool, absorbs: Set[int] }

  pure def isRefused(s: Core, p: Told): bool = or {
    not(s.holds(p.id)) and p.id.in(s.gone) and (p.early or not(p.id.in(s.returning))),
    p.absorbs.exists(id => id.in(s.gone) and not(s.holds(id))),
  }

  pure def take(s: Core, p: Told): Core =
    if (s.isRefused(p)) {
      if (s.holds(p.id)) s else { ...s.told(p.id, "over"), gone: s.gone.union(Set(p.id)) }
    } else {
      val blank = {
        id: p.id, own: false, words: "", version: p.version, parts: p.parts, early: p.early, frozen: "",
        stopped: false, pushedOut: false, slots: [], departed: Set(), nextPart: 0, guides: Set(), asked: Set(),
      }
      val present = if (s.holds(p.id)) s else { ...s, captions: s.captions.append(blank) }
      val laid = present.at(p.id).fold(present, (r, x) => {
        val cut = r.cutAgain(x, p.parts)
        val newer = {
          ...x, version: p.version, parts: p.parts, early: p.early, frozen: "",
          slots: cut.slots, departed: cut.departed, nextPart: cut.nextPart,
        }
        val revised = { ...r.change(z => if (z.id == p.id) newer else z), orders: cut.orders }
        if (cut.slots.length() == 0) revised.leavesForGood(x) else revised
      })
      val alone = p.absorbs.fold(laid, (r, id) => r.without(id))
      { ...alone, returning: alone.returning.exclude(p.absorbs.union(Set(p.id))) }
    }

  action happens(after: Core, admits: bool): bool = c' = settle(after, admits)
  action nothingNewIsKnown = all { known' = known, versions' = versions, refused' = refused, absorbed' = absorbed }

  action init = all {
    val empty = { blocks: [], lower: false }
    c' = {
      now: 0, captions: [], gone: Set(), returning: Set(), orders: 0, appearances: 0,
      showTranslation: true, showOriginal: true, picture: empty, sent: empty, sentWhole: Set(), applied: Set(),
      answered: true, sentAt: 0, told: Map(),
    },
    known' = Map(),
    versions' = 99,
    refused' = Set(),
    absorbed' = Set(),
  }

  pure def lines(k: int -> Known): Set[int] = k.keys().filter(id => k.get(id).own)
  pure def pieces(k: int -> Known): Set[int] = k.keys().filter(id => not(k.get(id).own))

  // The user's typed lines.

  action lineComes = {
    nondet words = Set("waiting", "translated", "untranslated").oneOf()
    val id = known.keys().size() + 1
    val slot = { ...newSlot(0, 0, c.orders + 1, c.now), waits: false, changed: c.now }
    all {
      known.lines().size() < LINES,
      happens({
        ...c,
        orders: c.orders + 1,
        captions: c.captions.append({
          id: id, own: true, words: words, version: 0, parts: 1, early: false, frozen: "",
          stopped: false, pushedOut: false, slots: [slot], departed: Set(), nextPart: 1,
          guides: Set(), asked: Set(),
        }),
      }, false),
      known' = known.put(id, { own: true, words: words, early: false, frozen: false, closed: false }),
      versions' = versions,
      refused' = refused,
      absorbed' = absorbed,
    }
  }

  action resultComes = {
    nondet id = known.lines().oneOf()
    nondet words = Set("translated", "failed").oneOf()
    all {
      known.get(id).words == "waiting",
      happens(c.change(x => if (x.id == id) { ...x, words: words } else x), false),
      known' = known.put(id, { ...known.get(id), words: words }),
      versions' = versions,
      refused' = refused,
      absorbed' = absorbed,
    }
  }

  action lineIsWithdrawn = {
    nondet id = known.lines().oneOf()
    all { happens(c.without(id), false), nothingNewIsKnown }
  }

  action guideComes = {
    nondet id = known.lines().oneOf()
    nondet line = Set("source", "translation").oneOf()
    all {
      happens(c.change(x =>
        if (x.id == id and x.asked.contains(line)) { ...x, guides: x.guides.union(Set(line)) } else x), false),
      nothingNewIsKnown,
    }
  }

  action guidesChange = all {
    happens(c.change(x => { ...x, guides: Set(), asked: Set() }), false),
    nothingNewIsKnown,
  }

  // The other side.

  action pieceIsTold(id: int, parts: int, early: bool, absorbs: Set[int]): bool = {
    val piece = { id: id, version: versions + 1, parts: parts, early: early, absorbs: absorbs }
    val refuses = c.isRefused(piece)
    all {
      happens(c.take(piece), not(refuses)),
      known' = known.put(id, { own: false, words: "", early: early, frozen: false, closed: false }),
      versions' = versions + 1,
      refused' = if (refuses and not(c.holds(id)) and not(id.in(c.returning))) refused.union(Set(id)) else refused,
      absorbed' = if (refuses) absorbed else absorbed.union(absorbs),
    }
  }

  action pieceComes = {
    nondet parts = 1.to(3).oneOf()
    nondet early = Set(true, false).oneOf()
    all { known.pieces().size() < PIECES, pieceIsTold(known.keys().size() + 1, parts, early, Set()) }
  }

  action pieceChanges = {
    nondet id = known.pieces().oneOf()
    nondet parts = 1.to(3).oneOf()
    nondet early = Set(true, false).oneOf()
    all {
      not(known.get(id).closed),
      early implies known.get(id).early and not(known.get(id).frozen),
      pieceIsTold(id, parts, early, Set()),
    }
  }

  action pieceAbsorbs = {
    nondet id = known.pieces().oneOf()
    nondet other = known.pieces().oneOf()
    nondet parts = 1.to(3).oneOf()
    all {
      id != other,
      not(known.get(id).closed) and not(known.get(other).closed),
      not(known.get(id).early) and not(known.get(other).early),
      pieceIsTold(id, parts, false, Set(other)),
    }
  }

  action pieceFreezes = {
    nondet id = known.pieces().oneOf()
    nondet returns = Set(true, false).oneOf()
    all {
      known.get(id).early and not(known.get(id).frozen) and not(known.get(id).closed),
      happens(c.change(x =>
        if (x.id == id) { ...x, frozen: if (returns) "may return" else "stays away" } else x), false),
      known' = known.put(id, { ...known.get(id), frozen: true }),
      versions' = versions,
      refused' = refused,
      absorbed' = absorbed,
    }
  }

  action pieceIsGone = {
    nondet id = known.pieces().oneOf()
    all {
      known.get(id).early and not(known.get(id).closed),
      happens({ ...c.without(id), returning: c.returning.exclude(Set(id)) }, false),
      known' = known.put(id, { ...known.get(id), closed: true }),
      versions' = versions,
      refused' = refused,
      absorbed' = absorbed,
    }
  }

  action listeningStops = all {
    happens(c.change(x => if (x.own) x else { ...x, stopped: true }), false),
    known' = known.keys().mapBy(id => { ...known.get(id), closed: true }),
    versions' = versions,
    refused' = refused,
    absorbed' = absorbed,
  }

  // The user's switches, the renderer and time.

  action userChangesView = {
    nondet translation = Set(true, false).oneOf()
    nondet original = Set(true, false).oneOf()
    all {
      translation != c.showTranslation or original != c.showOriginal,
      happens({ ...c, showTranslation: translation, showOriginal: original }, true),
      nothingNewIsKnown,
    }
  }

  action captionsAreSwitchedOffAndOn = {
    val pieces = c.captions.numbered().map(i => c.captions[i]).filter(x => not(x.own))
    val empty = { blocks: [], lower: false }
    all {
      c' = {
        ...pieces.fold(c, (r, x) => r.told(x.id, "over")),
        captions: [], picture: empty, sent: empty, sentWhole: Set(), applied: Set(), appearances: 0,
        answered: false, sentAt: c.now,
        gone: c.gone.union(c.captions.numbered().map(i => c.captions[i].id)),
        returning: c.returning.union(pieces.filter(x => x.early).map(x => x.id)),
      },
      nothingNewIsKnown,
    }
  }

  action rendererAnswers = all {
    not(c.answered),
    happens({ ...c, answered: true, applied: c.sentWhole }, true),
    nothingNewIsKnown,
  }

  action rendererIsReplaced = {
    val drawn = { ...c, answered: false, applied: Set() }.settle(true)
    all {
      c' = { ...drawn, sent: drawn.picture, sentWhole: drawn.whole().map(x => x.version), answered: false, sentAt: c.now },
      nothingNewIsKnown,
    }
  }

  action timePasses = {
    nondet seconds = PASSING_TIMES.oneOf()
    all {
      c.answered or c.now + seconds < c.sentAt + 2,
      happens({ ...c, now: c.now + seconds }, true),
      nothingNewIsKnown,
    }
  }

  action step = any {
    lineComes, resultComes, lineIsWithdrawn, guideComes, guidesChange,
    pieceComes, pieceChanges, pieceAbsorbs, pieceFreezes, pieceIsGone, listeningStops,
    userChangesView, captionsAreSwitchedOffAndOn, rendererAnswers, rendererIsReplaced, timePasses,
  }

  action busyStep = any {
    lineComes, pieceComes, pieceChanges, pieceAbsorbs, pieceFreezes, rendererAnswers, timePasses,
  }

  // What must hold.

  val ids = c.captions.numbered().map(i => c.captions[i].id)
  val atMostTwo = c.picture.blocks.length() <= VISIBLE and c.sent.blocks.length() <= VISIBLE
  val nothingComesBack = ids.intersect(c.gone).forall(id => not(known.get(id).own) and not(id.in(refused)))
  val nothingStays = c.picture.blocks.numbered().forall(i =>
    c.picture.blocks[i].leavesAt > c.now and c.picture.blocks[i].leavesAt <= c.now + STAYS)
  val nothingWaitsLonger = c.waiting().numbered().forall(i => c.waiting()[i].slot.since + LONGEST_WAIT > c.now)
  val wholeIsSeen = c.told.keys().filter(id => c.told.get(id) == "whole").forall(id =>
    c.at(id).exists(x => x.version.in(c.applied)))
  val whoLeftIsTold = known.pieces().exclude(ids).exclude(absorbed).forall(id =>
    not(known.get(id).closed) implies c.told.keys().contains(id) and c.told.get(id) == "over")
  val partsKeepTheirOrder = c.captions.numbered().forall(i => {
    val slots = c.captions[i].slots
    slots.numbered().forall(a => slots.numbered().forall(b =>
      (slots[a].position < slots[b].position and slots[a].waits) implies slots[b].waits or slots[b].order < slots[a].order))
  })
  val rendererIsCurrent = c.answered implies c.sent == c.picture

  val safe = and {
    atMostTwo, nothingComesBack, nothingStays, nothingWaitsLonger, wholeIsSeen, whoLeftIsTold, partsKeepTheirOrder, rendererIsCurrent,
  }

  val two = c.picture.blocks.length() == 2
  val stayedBelow = c.picture.lower
  val somethingWaits = c.waiting().length() > 0
  val wasSeenWhole = c.told.keys().exists(id => c.told.get(id) == "whole")
  val twoPartsShown = two and c.picture.blocks[0].id == c.picture.blocks[1].id
  val somethingWasRefused = refused != Set()
  val aDraftReturned = c.picture.blocks.numbered().exists(i => c.gone.contains(c.picture.blocks[i].id))
}

module real {
  import captions(
    STAYS = 8, LONGEST_WAIT = 1, UPPER_STAYS = 2, READING = 1, LINES = 4, PIECES = 5,
    PASSING_TIMES = Set(1, 3, 5, 8),
  ).*
}
