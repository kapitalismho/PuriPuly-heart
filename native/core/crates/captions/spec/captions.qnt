module captions {
  const STAYS: int
  const WAITS: int
  const LINES: int
  const PASSING_TIMES: Set[int]

  type Line = { peer: bool, words: str }

  type Caption = {
    id: int,
    appearance: int,
    leavesIn: int,
    visible: List[int],
    guides: Set[str],
    asked: Set[str],
  }

  type Block = { id: int, primary: int, secondary: int, primaryGuide: bool, secondaryGuide: bool, roomBelow: bool, leavesIn: int }
  type Picture = { blocks: List[Block], lower: bool }

  type Core = {
    said: int -> Line,
    captions: List[Caption],
    appearances: int,
    showTranslation: bool,
    showOriginal: bool,
    translating: bool,
    picture: Picture,
    sent: Picture,
    unansweredFor: int,
    answered: bool,
  }

  pure val VISIBLE = 2

  var c: Core

  var withdrawn: Set[int]
  var leftForGood: Set[int]

  type Words = { primary: int, primaryIs: str, secondary: int, secondaryIs: str }
  pure val Nothing = { primary: 0, primaryIs: "", secondary: 0, secondaryIs: "" }

  pure def wordsOf(s: Core, id: int): Words = {
    val line = s.said.get(id)
    val source = id * 10
    val translation = id * 10 + 1
    val sourceOnly = { ...Nothing, primary: source, primaryIs: "source" }
    if (not(line.peer))
      if (line.words == "translated" and s.showTranslation)
        { ...sourceOnly, secondary: translation, secondaryIs: "translation" }
      else sourceOnly
    else if (not(s.translating) or line.words == "untranslated") sourceOnly
    else if (line.words == "translated") {
      primary: translation, primaryIs: "translation",
      secondary: if (s.showOriginal) source else 0, secondaryIs: if (s.showOriginal) "source" else "",
    }
    else if (line.words == "failed" and s.showOriginal) { ...Nothing, secondary: source, secondaryIs: "source" }
    else Nothing
  }

  pure def hasRoomBelow(s: Core, x: Caption): bool = {
    val line = s.said.get(x.id)
    if (line.peer or line.words == "translated") s.wordsOf(x.id).secondary != 0
    else s.showTranslation and (line.words != "untranslated" or not(x.guides.contains("source")))
  }

  pure def isShown(w: Words): bool = w != Nothing
  pure def textOf(w: Words): List[int] = [w.primary, w.secondary]

  pure def keep(s: Core, p: (Caption) => bool): Core =
    { ...s, captions: s.captions.foldl([], (l, x) => if (p(x)) l.append(x) else l) }

  pure def change(s: Core, f: (Caption) => Caption): Core =
    { ...s, captions: s.captions.foldl([], (l, x) => l.append(f(x))) }

  pure def expire(s: Core): Core = s.keep(x => x.leavesIn != 0)

  pure def givePlaces(s: Core): Core =
    range(0, s.captions.length()).foldl(s, (r, i) => {
      val x = r.captions[i]
      if (x.appearance > 0 or not(r.wordsOf(x.id).isShown())) r
      else { ...r, appearances: r.appearances + 1, captions: r.captions.replaceAt(i, { ...x, appearance: r.appearances + 1 }) }
    })

  pure def displace(s: Core): Core = {
    val shown = s.captions.indices().map(i => s.captions[i]).filter(x => s.wordsOf(x.id).isShown())
    s.keep(x => not(shown.contains(x)) or shown.filter(y => y.appearance > x.appearance).size() < VISIBLE)
  }

  pure def renew(s: Core): Core = s.change(x => {
    val w = s.wordsOf(x.id)
    if (not(w.isShown())) { ...x, visible: [] }
    else {
      ...x,
      leavesIn: if (x.visible == w.textOf()) x.leavesIn else STAYS,
      visible: w.textOf(),
      asked: x.asked.union(Set(w.primaryIs, w.secondaryIs)).exclude(Set("")),
    }
  })

  pure def draw(s: Core): Core = {
    val shown = s.captions.indices().map(i => s.captions[i]).filter(x => x.visible != [])
    def block(x) = {
      val w = s.wordsOf(x.id)
      {
        id: x.id, primary: w.primary, secondary: w.secondary,
        primaryGuide: x.guides.contains(w.primaryIs), secondaryGuide: x.guides.contains(w.secondaryIs),
        roomBelow: s.hasRoomBelow(x), leavesIn: x.leavesIn,
      }
    }
    val blocks = range(1, s.appearances + 1).foldl([], (l, appearance) =>
      shown.filter(x => x.appearance == appearance).fold(l, (m, x) => m.append(block(x))))
    val before = s.picture.blocks
    val lower =
      if (blocks.length() != 1 or before.length() == 0) false
      else if (before.length() == 2) before[1].id == blocks[0].id
      else s.picture.lower and before[0].id == blocks[0].id
    { ...s, picture: { blocks: blocks, lower: lower } }
  }

  pure def send(s: Core): Core =
    if (s.answered and s.sent != s.picture) { ...s, sent: s.picture, unansweredFor: 0, answered: false } else s

  pure def settle(s: Core): Core = s.expire().givePlaces().displace().renew().draw().send()

  pure def ids(s: Core): Set[int] = s.captions.indices().map(i => s.captions[i].id)

  action happens(after: Core): bool = {
    val drawn = settle(after)
    all {
      c' = drawn,
      leftForGood' = leftForGood.union(c.ids().exclude(drawn.ids())),
      withdrawn' = withdrawn,
    }
  }

  action init = all {
    val empty = { blocks: [], lower: false }
    c' = {
      said: Map(), captions: [], appearances: 0, showTranslation: true, showOriginal: true, translating: true,
      picture: empty, sent: empty, unansweredFor: 0, answered: true,
    },
    withdrawn' = Set(),
    leftForGood' = Set(),
  }

  pure def finishes(words: str): bool = words != "waiting"

  action lineComes = {
    nondet peer = Set(true, false).oneOf()
    nondet words = Set("waiting", "translated", "untranslated").oneOf()
    val id = c.said.keys().size() + 1
    all {
      id <= LINES,
      happens({
        ...c,
        said: c.said.put(id, { peer: peer, words: words }),
        captions: c.captions.append({
          id: id, appearance: 0, leavesIn: if (words.finishes()) WAITS else -1,
          visible: [], guides: Set(), asked: Set(),
        }),
      }),
    }
  }

  action resultComes = {
    nondet id = c.said.keys().oneOf()
    nondet words = Set("translated", "failed").oneOf()
    all {
      c.said.get(id).words == "waiting",
      happens({
        ...c.change(x => if (x.id == id and x.leavesIn < 0) { ...x, leavesIn: WAITS } else x),
        said: c.said.put(id, { ...c.said.get(id), words: words }),
      }),
    }
  }

  action lineIsWithdrawn = {
    nondet id = c.said.keys().oneOf()
    val drawn = settle(c.keep(x => x.id != id))
    all {
      c' = drawn,
      leftForGood' = leftForGood.union(c.ids().exclude(drawn.ids())),
      withdrawn' = withdrawn.union(Set(id)),
    }
  }

  action guideComes = {
    nondet id = c.said.keys().oneOf()
    nondet line = Set("source", "translation").oneOf()
    happens(
      c.change(x => if (x.id == id and x.asked.contains(line)) { ...x, guides: x.guides.union(Set(line)) } else x))
  }

  action guidesChange = happens(c.change(x => { ...x, guides: Set(), asked: Set() }))

  action userChangesView = {
    nondet translation = Set(true, false).oneOf()
    nondet original = Set(true, false).oneOf()
    nondet translating = Set(true, false).oneOf()
    happens({ ...c, showTranslation: translation, showOriginal: original, translating: translating })
  }

  action rendererAnswers = happens({ ...c, answered: true })

  action rendererIsReplaced = {
    val drawn = settle({ ...c, answered: false })
    all {
      c' = { ...drawn, sent: drawn.picture, unansweredFor: 0, answered: false },
      leftForGood' = leftForGood.union(c.ids().exclude(drawn.ids())),
      withdrawn' = withdrawn,
    }
  }

  pure def older(p: Picture, seconds: int): Picture = {
    ...p,
    blocks: p.blocks.foldl([], (l, x) => l.append({ ...x, leavesIn: if (x.leavesIn < seconds) 0 else x.leavesIn - seconds })),
  }

  action timePasses = {
    nondet seconds = PASSING_TIMES.oneOf()
    def less(leavesIn) = if (leavesIn < 0) leavesIn else if (leavesIn < seconds) 0 else leavesIn - seconds
    all {
      c.answered or c.unansweredFor + seconds < 2,
      happens({
        ...c.change(x => { ...x, leavesIn: less(x.leavesIn) }),
        unansweredFor: if (c.answered) 0 else c.unansweredFor + seconds,
        picture: c.picture.older(seconds),
        sent: c.sent.older(seconds),
      }),
    }
  }

  action step = any {
    lineComes, resultComes, lineIsWithdrawn, guideComes, guidesChange, userChangesView, rendererAnswers,
    rendererIsReplaced, timePasses,
  }

  action busyStep = any { lineComes, resultComes, guideComes, rendererAnswers, timePasses }

  action orderStep = any {
    lineComes, resultComes, lineIsWithdrawn, rendererAnswers, rendererIsReplaced, timePasses,
  }

  val sentNow = not(c.answered) and c.unansweredFor == 0
  val sentIds = c.sent.blocks.indices().map(i => c.sent.blocks[i].id)

  val nothingOldIsSent = sentNow implies and {
    c.sent.blocks.indices().forall(i => c.sent.blocks[i].leavesIn > 0),
    c.picture == c.sent implies sentIds.intersect(withdrawn.union(leftForGood)) == Set(),
  }
  val nothingComesBack = c.ids().intersect(withdrawn.union(leftForGood)) == Set()
  val atMostTwo = c.picture.blocks.length() <= VISIBLE and c.sent.blocks.length() <= VISIBLE
  val rendererIsCurrent = c.answered implies c.sent == c.picture
  val leavesInTime = c.picture.blocks.indices().forall(i =>
    c.picture.blocks[i].leavesIn > 0 and c.picture.blocks[i].leavesIn <= STAYS)

  val safe = and { nothingOldIsSent, nothingComesBack, atMostTwo, rendererIsCurrent, leavesInTime }

  val two = c.picture.blocks.length() == 2
  val stayedBelow = c.picture.lower
  val fullyRead = c.picture.blocks.indices().exists(i =>
    c.picture.blocks[i].primaryGuide and c.picture.blocks[i].secondaryGuide)
  val stillAwaited = leftForGood.exists(id => c.said.get(id).words == "waiting")
  val onlyOriginal = c.picture.blocks.indices().exists(i => c.picture.blocks[i].primary == 0)
  val newerIsWaiting = not(c.answered) and c.sent != c.picture
}

module real {
  import captions(STAYS = 8, WAITS = 5, LINES = 4, PASSING_TIMES = Set(1, 3, 5, 8)).*
}

module small {
  import captions(STAYS = 3, WAITS = 2, LINES = 1, PASSING_TIMES = Set(1, 3)).*
}

module smallAndMany {
  import captions(STAYS = 3, WAITS = 2, LINES = 3, PASSING_TIMES = Set(1, 3)).*
}
