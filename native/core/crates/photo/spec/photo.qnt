module photo {
  const OFFERED: int
  const KEPT: int
  const OPENS: int
  const PREPARES: int
  const STARTS: int
  const STOPS: int
  const ANSWERS: int
  const RESTS: int
  const LIMITED: int
  const PASSING_TIMES: Set[int]
  const AGES: Set[int]
  const PHOTOS: int

  pure val DAILY = 20
  pure val RESTARTS = 2

  pure val OFF = -1

  type Card = {
    id: int, phase: str, attempt: int, uploads: int, again: bool, visible: bool, failure: str,
    model: str, line: str, tries: int, picture: str, sent: bool, sentToday: bool,
    blocks: List[int], begun: bool, excluded: int, drawn: bool, mayBuzz: bool,
    offerLeft: int, keptLeft: int, openLeft: int, pictureLeft: int,
  }

  type Core = {
    plan: str,
    used: int,
    card: Card,
    waiting: int,
    waitingLeft: int,
    asking: bool,
    limitLeft: int,
    renderer: str,
    rendererLeft: int,
    restartsLeft: int,
    rendererStarts: int,
    untold: bool,
    answerLeft: int,
    questions: int,
    buzzes: int,
    closing: bool,
  }

  pure val NOTHING: Card = {
    id: 0, phase: "none", attempt: 0, uploads: 0, again: false, visible: false, failure: "",
    model: "", line: "closed", tries: 0, picture: "not asked", sent: false, sentToday: false,
    blocks: [], begun: false, excluded: 0, drawn: false, mayBuzz: false,
    offerLeft: OFF, keptLeft: OFF, openLeft: OFF, pictureLeft: OFF,
  }

  var c: Core
  var taken: int
  var pulled: Set[int]
  var uploadsOf: int -> int
  var failuresOf: int -> int
  var restartsInARow: int
  var uploadedUnasked: bool

  pure def onCard(s: Core, f: (Card) => Card): Core = { ...s, card: f(s.card) }
  pure def hangUp(x: Card): Card = { ...x, line: "closed", openLeft: OFF, sent: false }
  pure def isGemini(s: Core): bool = Set("gemini managed", "gemini alone").contains(s.plan)
  pure def isWaiting(x: Card): bool = Set("offer", "limited").contains(x.phase)

  pure def hasRenderer(s: Core): bool = Set("starting", "running").contains(s.renderer)

  pure def changed(s: Core): Core = { ...s, untold: true }

  pure def tell(s: Core): Core =
    if (s.untold and s.hasRenderer()) { ...s, untold: false, answerLeft: ANSWERS } else s

  pure def settle(s: Core): Core = if (s.answerLeft == OFF) s.tell() else s

  pure def failed(s: Core, why: str): Core = s.changed().onCard(x => {
    ...x.hangUp(), phase: "failed", failure: why, begun: false,
    picture: if (x.picture == "asked") "not asked" else x.picture, pictureLeft: OFF,
    excluded: if (x.begun) x.excluded + 1 else x.excluded,
  })

  pure def open(s: Core, tries: int): Core =
    s.onCard(x => { ...x, line: "opening", tries: tries, openLeft: OPENS, sent: false })

  pure def startRenderer(s: Core): Core = {
    ...s.onCard(x => { ...x, mayBuzz: x.mayBuzz and x.blocks.length() == 0 }),
    renderer: "starting", rendererLeft: STARTS, rendererStarts: s.rendererStarts + 1, untold: true, answerLeft: OFF,
  }

  pure def stopRenderer(s: Core): Core =
    if (s.hasRenderer()) { ...s, renderer: "stopping", rendererLeft: STOPS, answerLeft: OFF }
    else if (s.renderer == "resting") { ...s, renderer: "off", rendererLeft: OFF }
    else s

  pure def offer(s: Core, id: int, left: int, limited: bool): Core = {
    val offered = {
      ...s.changed(),
      restartsLeft: if (s.renderer == "resting") RESTARTS - 1 else RESTARTS,
      waiting: 0, waitingLeft: OFF,
      card: {
        ...NOTHING, id: id, phase: if (limited) "limited" else "offer",
        model: if (s.isGemini()) { if (s.used < DAILY) "helium" else "fallback" } else "usual",
        offerLeft: left, keptLeft: left + KEPT - OFFERED,
      },
    }
    val opened = if (limited) offered else offered.open(1)
    if (opened.renderer == "off") opened.startRenderer() else opened
  }

  pure def photographed(s: Core, id: int, left: int): Core = {
    val spent = s.plan == "gemini managed" and s.used == DAILY
    if (s.closing or left <= 0 or s.plan == "none") s
    else if (s.plan != "managed" and not(spent)) s.offer(id, left, false)
    else if (s.limitLeft > 0) s.offer(id, left, true)
    else if (not(spent)) s.offer(id, left, false)
    else { ...s, waiting: id, waitingLeft: left, asking: true }
  }

  pure def pull(s: Core, id: int): Core =
    if (s.card.id != id or not(s.hasRenderer())) s
    else if (s.card.phase == "offer") s.changed().onCard(x => {
      ...x, phase: "preparing", attempt: 1, visible: true, mayBuzz: true, picture: "asked", pictureLeft: PREPARES,
    }).tell()
    else if (s.card.attempt > 0) s.changed().onCard(x => { ...x, visible: true })
    else s

  pure def ask(s: Core): Core =
    if (s.card.line == "open" and s.card.picture == "ready")
      { ...s.changed().onCard(x => { ...x, line: "asked", sent: false }), questions: s.questions + 1 }
    else s

  pure def spendAll(s: Core): Core = { ...s, used: DAILY }

  pure def limitedBy(s: Core, why: str): Core = if (why == "limit") { ...s, limitLeft: LIMITED } else s

  pure def notOpened(s: Core, why: str): Core = {
    val helium = s.card.model == "helium"
    if (s.card.again or (s.isGemini() and not(helium))) s.limitedBy(why).failed(why)
    else if (helium and Set("quota", "unavailable").contains(why)) {
      val counted = if (why == "quota") s.spendAll() else s
      counted.onCard(x => { ...x, model: "fallback" }).open(1)
    }
    else if (Set("again", "quota", "unavailable", "timeout").contains(why) and s.card.tries < 2) s.open(s.card.tries + 1)
    else s.limitedBy(why).failed(why)
  }

  pure def notAnswered(s: Core, why: str): Core = {
    val helium = s.card.model == "helium"
    val google = helium or (s.plan == "gemini alone" and s.card.model == "fallback")
    val counted = if (helium and why == "quota" and (not(s.card.sent) or s.card.sentToday)) s.spendAll() else s
    val switches = helium and s.card.blocks.length() == 0 and Set("quota", "unavailable").contains(why)
    val mayRetry = and {
      Set("again", "quota", "unavailable", "timeout").contains(why),
      not(s.card.again), s.card.uploads < 2,
      not(s.isGemini()) or helium,
      not(s.card.sent) or google,
      switches or not(helium and (why == "quota" or s.used == DAILY)),
    }
    if (not(mayRetry)) counted.limitedBy(why).failed(why)
    else counted.changed().onCard(x => {
      ...x, model: if (switches) "fallback" else x.model, again: true, phase: "preparing",
      attempt: if (x.sent) x.attempt + 1 else x.attempt,
      blocks: [], begun: false, excluded: 0, drawn: false, mayBuzz: true,
    }).open(1)
  }

  pure def ended(s: Core): Core =
    if (s.card.line != "asked") s
    else if (s.card.begun) s.notAnswered("unreadable")
    else if (s.card.blocks.length() == 0 and s.card.excluded > 0) s.notAnswered("nothing usable")
    else s.changed().onCard(x => {
      ...x.hangUp(),
      phase: if (x.blocks.length() == 0) "no_text" else if (x.excluded > 0) "partial" else "completed",
    })

  pure def gone(s: Core): Core = {
    val told = if (s.card.picture == "asked") s.failed("not prepared") else s
    if (told.closing or told.restartsLeft == 0) { ...told, renderer: "off", rendererLeft: OFF, answerLeft: OFF }
    else {
      ...told, renderer: "resting", rendererLeft: RESTS * (RESTARTS + 1 - told.restartsLeft),
      restartsLeft: told.restartsLeft - 1, answerLeft: OFF,
    }
  }

  pure def rendererAlarm(s: Core): Core =
    if (s.renderer == "running" and s.answerLeft == 0) { ...s, renderer: "stopping", answerLeft: OFF }
    else if (s.rendererLeft != 0) s
    else if (s.renderer == "resting") s.startRenderer()
    else if (s.renderer == "starting") s.stopRenderer()
    else { ...s, rendererLeft: OFF }

  pure def cardAlarm(s: Core): Core =
    if (s.card.id == 0) s
    else if (s.card.keptLeft == 0) { ...s.changed(), card: NOTHING }
    else if (s.card.isWaiting() and s.card.offerLeft == 0) s.changed().onCard(x => { ...x.hangUp(), phase: "expired" })
    else if (s.card.pictureLeft == 0) s.failed("not prepared").stopRenderer()
    else if (s.card.openLeft == 0) s.notOpened("timeout")
    else s

  pure def less(left: int, time: int): int = if (left < 0) OFF else if (left < time) 0 else left - time

  pure def spend(s: Core, time: int): Core = {
    ...s,
    waiting: if (s.waitingLeft.less(time) > 0) s.waiting else 0,
    waitingLeft: if (s.waitingLeft.less(time) > 0) s.waitingLeft.less(time) else OFF,
    limitLeft: s.limitLeft.less(time),
    rendererLeft: s.rendererLeft.less(time),
    answerLeft: if (s.renderer == "running") s.answerLeft.less(time) else s.answerLeft,
    card: {
      ...s.card,
      offerLeft: if (s.card.isWaiting()) s.card.offerLeft.less(time) else OFF,
      keptLeft: s.card.keptLeft.less(time),
      openLeft: s.card.openLeft.less(time),
      pictureLeft: s.card.pictureLeft.less(time),
    },
  }

  pure def soonest(s: Core, most: int): int =
    Set(if (s.card.isWaiting()) s.card.offerLeft else OFF, s.card.keptLeft, s.card.openLeft, s.card.pictureLeft, s.rendererLeft,
      if (s.renderer == "running") s.answerLeft else OFF)
      .filter(left => left >= 0).fold(most, (least, left) => if (left < least) left else least)

  pure def advance(s: Core, time: int): Core =
    range(0, 14).foldl({ core: s, left: time }, (r, _) => {
      val passed = r.core.soonest(r.left)
      { core: r.core.spend(passed).rendererAlarm().cardAlarm().cardAlarm().settle(), left: r.left - passed }
    }).core

  action happens(after: Core, failure: bool): bool = all {
    c' = after.settle(),
    uploadsOf' = if (after.questions > c.questions) uploadsOf.put(after.card.id, uploadsOf.get(after.card.id) + 1) else uploadsOf,
    uploadedUnasked' = (uploadedUnasked or after.questions > c.questions and not(pulled.contains(after.card.id))),
    failuresOf' = if (failure and c.card.id != 0) failuresOf.setBy(c.card.id, n => n + 1) else failuresOf,
    restartsInARow' = if (after.card.id != 0 and after.card.id != c.card.id) 0 else restartsInARow + after.rendererStarts - c.rendererStarts,
  }

  action still = all { taken' = taken, pulled' = pulled }

  action init = all {
    nondet plan = Set("managed", "custom", "gemini managed", "gemini alone").oneOf()
    nondet used = Set(0, 19, 20).oneOf()
    c' = {
      plan: plan, used: used, card: NOTHING, waiting: 0, waitingLeft: OFF, asking: false, limitLeft: OFF,
      renderer: "off", rendererLeft: OFF, restartsLeft: 0, rendererStarts: 0,
      untold: false, answerLeft: OFF, questions: 0, buzzes: 0, closing: false,
    },
    taken' = 0,
    pulled' = Set(),
    uploadsOf' = 0.to(PHOTOS).mapBy(_ => 0),
    failuresOf' = 0.to(PHOTOS).mapBy(_ => 0),
    restartsInARow' = 0,
    uploadedUnasked' = false,
  }

  action photoIsTaken = {
    nondet age = AGES.oneOf()
    all {
      taken' = taken + 1, pulled' = pulled,
      happens(c.photographed(taken + 1, OFFERED - age), false),
    }
  }

  action olderPhotoComes = all { c.card.id != 0 or c.waiting != 0, still, happens(c, false) }

  action userPulls = {
    nondet id = 1.to(taken).oneOf()
    all {
      taken > 0,
      taken' = taken,
      pulled' = if (c.card.id == id and c.card.phase == "offer" and c.hasRenderer()) pulled.union(Set(id)) else pulled,
      happens(c.pull(id), false),
    }
  }

  action userPullsWhatIsShown = all {
    c.card.id != 0,
    taken' = taken,
    pulled' = if (c.card.phase == "offer" and c.hasRenderer()) pulled.union(Set(c.card.id)) else pulled,
    happens(c.pull(c.card.id), false),
  }

  action userHides = {
    nondet id = 1.to(taken).oneOf()
    all {
      taken > 0, still,
      happens(if (c.card.id == id) c.changed().onCard(x => { ...x, visible: false }) else c, false),
    }
  }

  action serviceOpens = all {
    c.card.line == "opening", still,
    happens(c.onCard(x => { ...x, line: "open", openLeft: OFF }).ask(), false),
  }

  action serviceFails = {
    nondet why = Set("again", "last", "quota", "unavailable", "limit").oneOf()
    all {
      Set("opening", "asked").contains(c.card.line), still,
      happens(if (c.card.line == "opening") c.notOpened(why) else c.notAnswered(why), true),
    }
  }

  action requestIsSent = all {
    c.card.line == "asked", not(c.card.sent), still,
    happens({
      ...c.changed().onCard(x => { ...x, sent: true, sentToday: true, uploads: x.uploads + 1, phase: "requesting" }),
      used: if (c.card.model == "helium" and c.used < DAILY) c.used + 1 else c.used,
    }, false),
  }

  action blockBegins = all {
    c.card.sent, not(c.card.begun), still,
    happens(c.changed().onCard(x => { ...x, begun: true }), false),
  }

  action blockComes = {
    nondet usable = Set(true, false).oneOf()
    all {
      c.card.sent, c.card.begun, still,
      happens(c.changed().onCard(x =>
        if (usable) { ...x, begun: false, blocks: x.blocks.append(x.id) }
        else { ...x, begun: false, excluded: x.excluded + 1 }), false),
    }
  }

  action answerEnds = all { c.card.sent, still, happens(c.ended(), false) }

  action pictureComes = {
    nondet usable = Set(true, false).oneOf()
    all {
      c.card.id != 0, c.renderer == "running", still,
      happens(
        if (c.card.picture != "asked") c
        else if (usable) c.onCard(x => { ...x, picture: "ready", pictureLeft: OFF }).ask()
        else c.failed("not prepared"), false),
    }
  }

  action rendererIsReady = all {
    c.renderer == "starting", still,
    happens({ ...c, renderer: "running", rendererLeft: OFF }, false),
  }

  action rendererAnswers = all {
    c.hasRenderer(), c.answerLeft != OFF, still,
    happens({ ...c, answerLeft: OFF }, false),
  }

  action rendererEnds = all {
    Set("starting", "running", "stopping").contains(c.renderer), still,
    happens(c.gone(), false),
  }

  action blockIsDrawn = {
    nondet attempt = Set(1, 2).oneOf()
    val buzzes = c.card.attempt == attempt and c.card.blocks.length() > 0 and not(c.card.drawn) and c.card.mayBuzz
    all {
      c.renderer == "running", c.card.id != 0, still,
      happens(
        if (buzzes) { ...c.changed().onCard(x => { ...x, drawn: true, mayBuzz: false }).tell(), buzzes: c.buzzes + 1 } else c,
        false),
    }
  }

  action allowanceComes = {
    nondet spent = Set(true, false).oneOf()
    all {
      c.asking, still,
      happens(
        if (c.waiting != 0) { ...c, asking: false }.offer(c.waiting, c.waitingLeft, spent) else { ...c, asking: false },
        false),
    }
  }

  action routeChanges = {
    nondet plan = Set("none", "managed", "custom", "gemini managed", "gemini alone").oneOf()
    all { still, happens({ ...c, plan: plan, untold: c.untold or c.card.id != 0, card: NOTHING, waiting: 0, waitingLeft: OFF }, false) }
  }

  action dayTurns = all {
    still,
    happens({ ...c.onCard(x => { ...x, sentToday: false }), used: 0 }, false),
  }

  action appCloses = all {
    not(c.closing), still,
    happens({ ...c, closing: true, untold: c.untold or c.card.id != 0, card: NOTHING, waiting: 0, waitingLeft: OFF }.stopRenderer(), false),
  }

  action timePasses = {
    nondet milliseconds = PASSING_TIMES.oneOf()
    all { still, happens(c.advance(milliseconds), false) }
  }

  action step = any {
    photoIsTaken, olderPhotoComes, userPulls, userPullsWhatIsShown, userPullsWhatIsShown, userHides,
    serviceOpens, serviceOpens, serviceFails, requestIsSent, requestIsSent, blockBegins, blockBegins, blockComes,
    blockComes, answerEnds, pictureComes, pictureComes, rendererIsReady, rendererIsReady, rendererAnswers,
    rendererAnswers, rendererAnswers, rendererEnds, blockIsDrawn, allowanceComes, routeChanges, dayTurns, appCloses, timePasses,
  }

  action busyStep = any {
    photoIsTaken, userPullsWhatIsShown, userPullsWhatIsShown, serviceOpens, serviceOpens, serviceFails, requestIsSent,
    requestIsSent, blockBegins, blockComes, blockComes, answerEnds, pictureComes, pictureComes, rendererIsReady,
    rendererAnswers, rendererAnswers, rendererAnswers, rendererEnds, blockIsDrawn, allowanceComes, timePasses,
  }

  action pictureIsReady = all {
    c.renderer == "running", c.card.picture == "asked", still,
    happens(c.onCard(x => { ...x, picture: "ready", pictureLeft: OFF }).ask(), false),
  }

  action aMomentPasses = {
    nondet milliseconds = PASSING_TIMES.filter(time => time <= 2 * RESTS).oneOf()
    all { still, happens(c.advance(milliseconds), false) }
  }

  action nextPhotoIsTaken = all {
    Set("none", "completed", "partial", "no_text", "failed", "expired", "limited").contains(c.card.phase),
    photoIsTaken,
  }

  action calmStep = any {
    nextPhotoIsTaken, userPullsWhatIsShown, userPullsWhatIsShown, serviceOpens, serviceOpens, serviceOpens,
    all { not(c.card.again), serviceFails }, requestIsSent, requestIsSent, blockBegins, blockBegins, blockComes,
    blockComes, all { not(c.card.begun), answerEnds }, pictureIsReady, pictureIsReady, rendererIsReady, rendererIsReady,
    rendererAnswers, rendererAnswers, rendererAnswers, all { c.card.picture != "asked", c.card.id != 0, rendererEnds }, blockIsDrawn, blockIsDrawn, allowanceComes,
    dayTurns, aMomentPasses,
  }

  val withinBounds = and {
    taken <= 2, c.rendererStarts <= 4, c.card.blocks.length() <= 1, c.card.excluded <= 1,
    failuresOf.get(0) + failuresOf.get(1) + failuresOf.get(2) <= 1, c.buzzes <= 1,
  }

  action boundedStep = any {
    all { withinBounds, step },
    all { not(withinBounds), still, happens(c, false) },
  }

  val noUploadWithoutPull = not(uploadedUnasked)
  val resultsStayOnTheirPhoto = c.card.blocks.indices().forall(i => c.card.blocks[i] == c.card.id)
  val uploadedAgainOnlyAfterAFailure = 1.to(taken).forall(id => uploadsOf.get(id) <= 1 + failuresOf.get(id))
  val twoUploadsAtMost = 1.to(taken).forall(id => uploadsOf.get(id) <= 2)
  val restartsAreLimited = restartsInARow <= RESTARTS and c.restartsLeft <= RESTARTS
  val offersEnd = c.card.phase == "offer" implies c.card.offerLeft > 0
  val silenceEnds = and {
    c.card.line == "opening" implies c.card.openLeft > 0,
    c.card.picture == "asked" implies c.card.pictureLeft > 0,
    Set("starting", "resting").contains(c.renderer) implies c.rendererLeft > 0,
    c.answerLeft != OFF implies c.answerLeft > 0 and c.hasRenderer(),
  }
  val theNewestIsTold = c.hasRenderer() implies not(c.untold) or c.answerLeft != OFF
  val offersAreSeen = c.card.phase == "offer" and c.renderer == "off" implies restartsInARow == RESTARTS
  val dailyLimit = c.used <= DAILY
  val closedIsEmpty = c.closing implies c.card.id == 0

  val safe = and {
    noUploadWithoutPull, resultsStayOnTheirPhoto, uploadedAgainOnlyAfterAFailure, twoUploadsAtMost,
    restartsAreLimited, offersEnd, silenceEnds, theNewestIsTold, offersAreSeen, dailyLimit, closedIsEmpty,
  }

  val finished = Set("completed", "partial").contains(c.card.phase)
  val restartedWithAResult = finished and c.renderer == "running" and c.restartsLeft < RESTARTS
  val gaveUpOnTheRenderer = c.renderer == "off" and c.rendererStarts >= 3 and not(c.closing)
  val stuckPreparation = c.card.failure == "not prepared" and c.renderer == "stopping"
  val hangs = c.renderer == "stopping" and c.rendererLeft == OFF and not(c.closing) and c.card.phase == "offer"
  val answeredTheSecondTime = finished and c.card.attempt == 2
  val fellBack = finished and c.card.model == "fallback"
  val isLimited = c.card.phase == "limited"
  val expired = c.card.phase == "expired"
  val waitsForAllowance = c.waiting != 0
  val buzzed = c.buzzes > 0
}

module real {
  import photo(
    OFFERED = 10000, KEPT = 600000, OPENS = 10000, PREPARES = 15000, STARTS = 10000, STOPS = 3000, ANSWERS = 5000,
    RESTS = 250, LIMITED = 60000, AGES = Set(0, 4000, 10000),
    PASSING_TIMES = Set(250, 500, 3000, 6000, 10000, 15000, 590000), PHOTOS = 40
  ).*
}

module small {
  import photo(
    OFFERED = 2, KEPT = 5, OPENS = 2, PREPARES = 3, STARTS = 2, STOPS = 1, ANSWERS = 2, RESTS = 1, LIMITED = 3,
    AGES = Set(0), PASSING_TIMES = Set(1, 2), PHOTOS = 40
  ).*
}

module bounded {
  import photo(
    OFFERED = 2, KEPT = 5, OPENS = 2, PREPARES = 3, STARTS = 2, STOPS = 1, ANSWERS = 2, RESTS = 1, LIMITED = 3,
    AGES = Set(0), PASSING_TIMES = Set(1, 2), PHOTOS = 3
  ).*
}
