module admission {
  type Slot = { owner: int, turn: int, classifies: bool, taken: int, until: int }
  type Turn = { day: int, until: int, admissions: int, classified: bool, route: str }
  type Try = { model: str, metered: bool, outcome: str }
  type Photo = { day: int, until: int, settled: bool, missing: bool }
  type Run = {
    kind: str, item: int, day: int, deadline: int, limit: int, model: str, left: List[str], paid: bool, last: bool,
    cool: str -> int, step: str, opened: bool, visible: bool, tries: List[Try],
  }
  type Post = { by: int, model: str, spoken: bool, freeGone: bool }
  type World = {
    now: int, slots: int -> Slot, turns: int -> Turn, earlierTurns: int, cool: str -> int, terra: int,
    ledger: (int, str) -> { attempts: int, missing: int }, outcomes: (int, str, str) -> int, answered: int -> int,
    photos: int -> Photo, earlierPhotos: int, runs: int -> Run, asked: int, posts: Set[Post], sent: int, dropped: int,
    said: { to: int, what: str },
  }

  pure val SECOND = 1000
  pure val DAY = 86400 * SECOND
  pure val LEASE = 360 * SECOND
  pure val DEADLINE = 300 * SECOND
  pure val CLASSIFY = 4800
  pure val GOOGLE_TIME = 1000
  pure val FIRST_OUTPUT = 15 * SECOND
  pure val COOL = 5 * SECOND
  pure val PHOTO_DEADLINE = 240 * SECOND
  pure val PHOTO_LEASE = 300 * SECOND
  pure val TURN_ADMISSIONS = 15
  pure val DAILY_TURNS = 30
  pure val DAILY_PHOTOS = 50
  pure val TERRA_TOKENS = 10
  pure val TERRA_REPLY = 4

  pure val DECIDER = "perplexity/pplx-decider-v1.3:free"
  pure val PAID_DECIDER = "perplexity/pplx-decider-v1.3"
  pure val GOOGLE = "gemini-decision-2"
  pure val TERRA = "gpt-5.6-terra"
  pure val MUSE = "meta/muse-ember-1.1:free"
  pure val PAID_MUSE = "meta/muse-ember-1.1"
  pure val FREE = "openrouter-free"

  pure val TURNS = Set(1, 2, 3)
  pure val PHOTOS = Set(1, 2, 3)

  var w: World

  pure def dayOf(at: int): int = at / DAY
  pure def isLive(slot: Slot, at: int): bool = slot.until > at
  pure def isCool(cool: str -> int, scope: str, at: int): bool =
    if (cool.keys().contains(scope)) cool.get(scope) > at else false
  pure def isFree(model: str): bool = model == DECIDER or model == MUSE
  pure def says(world: World, r: int, what: str): World = { ...world, said: { to: r, what: what } }
  pure def add(counts: a -> int, key: a, more: int): a -> int =
    counts.put(key, more + if (counts.keys().contains(key)) counts.get(key) else 0)

  pure def isAvailable(job: Run, model: str, at: int): bool =
    not(job.cool.isCool(model, at)) and not(model.isFree() and job.cool.isCool(FREE, at))

  pure def limitOf(job: Run, model: str, at: int): int =
    if (job.kind != "classify" or model == GOOGLE or not(job.isAvailable(GOOGLE, at))) job.deadline
    else job.deadline - GOOGLE_TIME

  pure def isNext(job: Run, model: str, at: int): bool = and {
    model == PAID_DECIDER or (model == PAID_MUSE and not(job.paid)) implies job.cool.isCool(FREE, at),
    job.isAvailable(model, at),
    at < job.limitOf(model, at),
  }

  pure def settles(world: World, r: int, what: str): World = {
    val job = world.runs.get(r)
    val counted = job.tries.foldl(world, (seen, try) => {
      ...seen,
      ledger: {
        val key = (job.day, try.model)
        val was = if (seen.ledger.keys().contains(key)) seen.ledger.get(key) else { attempts: 0, missing: 0 }
        seen.ledger.put(key, { attempts: was.attempts + 1, missing: was.missing + if (try.metered) 0 else 1 })
      },
      outcomes: if (try.metered) seen.outcomes else seen.outcomes.add((job.day, try.model, try.outcome), 1),
      terra: seen.terra + if (try.model == TERRA and try.metered and job.day == dayOf(world.now)) TERRA_REPLY else 0,
    })
    {
      ...counted, runs: world.runs.keys().exclude(Set(r)).mapBy(other => world.runs.get(other)),
      slots: world.slots.keys().filter(s => world.slots.get(s).owner != r).mapBy(s => world.slots.get(s)),
      answered: counted.answered.add(job.day, 1),
    }.says(r, what)
  }

  pure def notes(world: World, r: int, metered: bool, outcome: str): World =
    { ...world, runs: world.runs.setBy(r, job => {
      val index = job.tries.length() - 1
      { ...job, tries: job.tries.replaceAt(index, { model: job.model, metered: metered, outcome: outcome }) }
    }) }

  pure def cools(world: World, r: int, scope: str, until: int): World = {
    ...world,
    cool: world.cool.put(scope, if (world.cool.isCool(scope, until)) world.cool.get(scope) else until),
    runs: world.runs.setBy(r, job => { ...job, cool: job.cool.put(scope, until) }),
  }

  pure def posts(world: World, r: int): World = {
    val job = world.runs.get(r)
    val able = job.left.select(model => job.isNext(model, world.now))
    if (able.length() == 0)
      world.settles(r, if (job.kind == "respond" and not(job.opened)) "service_shutdown" else "upstream_unavailable")
    else {
      val model = able.head()
      val index = job.left.indices().filter(i => job.left[i] == model).fold(0, (_, i) => i)
      val limit =
        if (model == GOOGLE) if (world.now + GOOGLE_TIME < job.deadline) world.now + GOOGLE_TIME else job.deadline
        else if (model == TERRA) world.now + FIRST_OUTPUT
        else job.limitOf(model, world.now)
      {
        ...world, sent: world.sent + 1,
        posts: world.posts.union(Set({
          by: r, model: model, spoken: job.visible, freeGone: job.paid or job.cool.isCool(FREE, world.now),
        })),
        runs: world.runs.set(r, {
          ...job, model: model, left: job.left.slice(index + 1, job.left.length()), step: "waiting",
          limit: if (limit < job.deadline) limit else job.deadline,
          tries: job.tries.append({ model: model, metered: false, outcome: "" }),
        }),
      }.says(0, "")
    }
  }

  pure def admits(world: World, turn: int, kind: str): World = {
    val r = world.asked + 1
    val at = world.now
    val today = dayOf(at)
    val asked = { ...world, asked: r }
    val known = world.turns.keys().contains(turn)
    val today_turns = world.turns.keys().filter(t => world.turns.get(t).day == today).size()
      + if (today == 0) world.earlierTurns else 0
    val exhausted =
      if (known) {
        val was = world.turns.get(turn)
        was.until <= at or was.admissions >= TURN_ADMISSIONS or (kind == "classify" and was.classified)
      } else false
    val open = Set(0, 1).filter(s => not(world.slots.keys().contains(s)) or not(world.slots.get(s).isLive(at)))
    val responding = world.slots.keys().exists(s => {
      val slot = world.slots.get(s)
      slot.isLive(at) and slot.turn == turn and not(slot.classifies)
    })
    if (exhausted) asked.says(r, "service_turn_exhausted")
    else if (not(known) and today_turns >= DAILY_TURNS) asked.says(r, "service_allowance_exhausted")
    else if (open == Set() or (kind == "respond" and responding)) asked.says(r, "service_busy")
    else {
      val slot = if (open.contains(0)) 0 else 1
      val was =
        if (known) world.turns.get(turn)
        else { day: today, until: at + DAY, admissions: 0, classified: false, route: "" }
      val route =
        if (kind == "classify" or was.route != "") was.route
        else if (world.terra < TERRA_TOKENS) "terra"
        else "muse"
      val until = if (was.until < at + DEADLINE) was.until else at + DEADLINE
      val deadline = if (kind == "classify" and at + CLASSIFY < until) at + CLASSIFY else until
      {
        ...asked,
        slots: world.slots.put(slot, { owner: r, turn: turn, classifies: kind == "classify", taken: at, until: at + LEASE }),
        turns: world.turns.put(turn, {
          ...was, admissions: was.admissions + 1, classified: was.classified or kind == "classify", route: route,
        }),
        runs: world.runs.put(r, {
          kind: kind, item: turn, day: today, deadline: deadline, limit: deadline, model: "", paid: route == "muse-paid",
          left: if (kind == "classify") [DECIDER, PAID_DECIDER, GOOGLE]
            else if (route == "terra") [TERRA, MUSE, PAID_MUSE]
            else if (route == "muse") [MUSE, PAID_MUSE]
            else [PAID_MUSE],
          last: was.admissions + 1 == TURN_ADMISSIONS, step: "waiting", opened: false, visible: false, tries: [],
          cool: world.cool.keys().filter(scope => world.cool.isCool(scope, at)).mapBy(scope => world.cool.get(scope)),
        }),
      }.posts(r)
    }
  }

  pure def moves(world: World, r: int, metered: bool, outcome: str): World = {
    val job = world.runs.get(r)
    val noted = world.notes(r, metered, outcome).cools(r, job.model, world.now + COOL)
    if (job.visible) noted.settles(r, "upstream_unavailable") else noted.posts(r)
  }

  pure def opens(world: World, r: int): World = {
    val job = world.runs.get(r)
    val route = if (job.model == PAID_MUSE) "muse-paid" else if (job.model == MUSE) "muse" else "terra"
    {
      ...world, turns: world.turns.setBy(job.item, was => { ...was, route: route }),
      runs: world.runs.set(r, { ...job, step: "streaming", opened: true }),
    }.says(0, "")
  }

  pure def answers(world: World, r: int, answer: str): World = {
    val job = world.runs.get(r)
    val rejected = world.notes(r, false, "provider_error")
    if (answer == "opens")
      if (job.kind == "respond") world.opens(r) else world.notes(r, true, "").settles(r, "classified")
    else if (answer == "unmetered") world.notes(r, false, "no_usage").settles(r, "classified")
    else if (answer == "busy") world.moves(r, false, "provider_error")
    else if (answer == "breaks") world.moves(r, false, "network_error")
    else if (answer == "spent") rejected.cools(r, FREE, (dayOf(world.now) + 1) * DAY).posts(r)
    else if (answer == "refuses") rejected.settles(r, if (job.kind == "respond") "provider_refusal" else "classified")
    else if (answer == "misconfigured")
      if (job.kind == "respond") rejected.settles(r, "service_shutdown") else rejected.posts(r)
    else {
      val garbled = world.notes(r, false, "invalid_response")
      if (job.kind == "respond") garbled.settles(r, "upstream_invalid_response") else garbled.posts(r)
    }
  }

  pure def streams(world: World, r: int, event: str): World = {
    val job = world.runs.get(r)
    if (event == "text")
      { ...world, runs: world.runs.set(r, { ...job, visible: true, limit: job.deadline }) }.says(0, "")
    else if (event == "completes") world.notes(r, true, "").settles(r, "completed")
    else if (event == "completes unmetered") world.notes(r, false, "no_usage").settles(r, "completed")
    else if (event == "breaks") world.moves(r, false, "network_error")
    else if (event == "stops") world.moves(r, false, "interrupted")
    else if (event == "refuses") world.notes(r, false, "interrupted").settles(r, "provider_refusal")
    else world.moves(r, event == "fails metered", "provider_error")
  }

  pure def expires(world: World, r: int): World = {
    val job = world.runs.get(r)
    if (job.kind == "classify" or job.limit < job.deadline) world.moves(r, false, "timeout")
    else world.notes(r, false, "timeout").settles(r, if (job.opened) "upstream_unavailable" else "service_shutdown")
  }

  pure def dies(world: World, r: int): World = {
    ...world, runs: world.runs.keys().exclude(Set(r)).mapBy(other => world.runs.get(other)),
    dropped: world.dropped + world.runs.get(r).tries.length(),
  }.says(0, "")

  pure def takesPhoto(world: World, photo: int): World = {
    val r = world.asked + 1
    val at = world.now
    val asked = { ...world, asked: r }
    val used = world.photos.keys().filter(p => world.photos.get(p).day == dayOf(at)).size()
      + if (dayOf(at) == 0) world.earlierPhotos else 0
    if (world.photos.keys().contains(photo)) asked.says(r, "photo_request_already_admitted")
    else if (used >= DAILY_PHOTOS) asked.says(r, "service_allowance_exhausted")
    else if (world.photos.keys().exists(p => not(world.photos.get(p).settled) and world.photos.get(p).until > at))
      asked.says(r, "service_busy")
    else {
      ...asked, photos: world.photos.put(photo, { day: dayOf(at), until: at + PHOTO_LEASE, settled: false, missing: true }),
      runs: world.runs.put(r, {
        kind: "photo", item: photo, day: dayOf(at), deadline: at + PHOTO_DEADLINE, limit: at + PHOTO_DEADLINE, model: "",
        left: [], paid: false, last: false, cool: Map(), step: "waiting", opened: false, visible: false, tries: [],
      }),
    }.says(0, "")
  }

  pure def settlesPhoto(world: World, r: int, metered: bool, what: str): World = {
    ...world, runs: world.runs.keys().exclude(Set(r)).mapBy(other => world.runs.get(other)),
    photos: world.photos.setBy(world.runs.get(r).item, photo => { ...photo, settled: true, missing: not(metered) }),
  }.says(r, what)

  pure def failsPhoto(world: World, r: int): World =
    world.settlesPhoto(r, false, if (world.runs.get(r).opened) "upstream_unavailable" else "photo_provider_unavailable")

  pure def leaves(world: World, r: int): World =
    if (world.runs.get(r).kind == "photo") world.settlesPhoto(r, false, "left")
    else world.notes(r, false, "aborted").settles(r, "left")

  pure def nextLimit(world: World): int =
    world.runs.keys().fold(world.now + 2 * DAY, (first, r) =>
      if (world.runs.get(r).limit < first) world.runs.get(r).limit else first)

  action init = {
    nondet turns = Set(0, 28).oneOf()
    nondet photos = Set(0, 48).oneOf()
    nondet admissions = Set(0, 12).oneOf()
    nondet left = Set(200 * SECOND, DAY / 2).oneOf()
    nondet terra = Set(0, 8, 10).oneOf()
    w' = {
      now: DAY / 2, slots: Map(), earlierTurns: turns, cool: Map(), terra: terra, ledger: Map(), outcomes: Map(), answered: Map(),
      turns: if (admissions == 0) Map()
        else Map(1 -> { day: 0, until: DAY / 2 + left, admissions: admissions, classified: false, route: "" }),
      photos: Map(), earlierPhotos: photos, runs: Map(), asked: 0, posts: Set(), sent: 0, dropped: 0,
      said: { to: 0, what: "" },
    }
  }

  action promptIsClassified = {
    nondet turn = TURNS.oneOf()
    w' = w.admits(turn, "classify")
  }

  action replyIsAsked = {
    nondet turn = TURNS.oneOf()
    w' = w.admits(turn, "respond")
  }

  action providerAnswers = {
    nondet r = w.runs.keys().filter(r => w.runs.get(r).step == "waiting" and w.runs.get(r).kind != "photo").oneOf()
    nondet answer = Set("opens", "unmetered", "busy", "breaks", "spent", "refuses", "misconfigured", "garbage").oneOf()
    all {
      answer == "spent" implies w.runs.get(r).model.isFree(),
      answer == "unmetered" implies w.runs.get(r).kind == "classify",
      w' = w.answers(r, answer),
    }
  }

  action streamStarts = {
    nondet r = w.runs.keys().filter(r => w.runs.get(r).step == "waiting" and w.runs.get(r).kind == "respond").oneOf()
    w' = w.answers(r, "opens")
  }

  action textArrives = {
    nondet r = w.runs.keys().filter(r => w.runs.get(r).step == "streaming" and w.runs.get(r).kind == "respond").oneOf()
    w' = w.streams(r, "text")
  }

  action streamGoesOn = {
    nondet r = w.runs.keys().filter(r => w.runs.get(r).step == "streaming" and w.runs.get(r).kind == "respond").oneOf()
    nondet event = Set(
      "text", "completes", "completes unmetered", "breaks", "stops", "refuses", "fails", "fails metered").oneOf()
    w' = w.streams(r, event)
  }

  action clientLeaves = {
    nondet r = w.runs.keys().oneOf()
    nondet closes = Set(true, false).oneOf()
    all { closes implies w.runs.get(r).step == "streaming", w' = w.leaves(r) }
  }

  action workerDies = {
    nondet r = w.runs.keys().oneOf()
    w' = w.dies(r)
  }

  action photoIsAsked = {
    nondet photo = PHOTOS.oneOf()
    w' = w.takesPhoto(photo)
  }

  action photoIsAnswered = {
    nondet r = w.runs.keys().filter(r => w.runs.get(r).step == "waiting" and w.runs.get(r).kind == "photo").oneOf()
    nondet answer = Set("opens", "busy", "breaks", "spent", "misconfigured").oneOf()
    w' =
      if (answer == "opens")
        { ...w, runs: w.runs.setBy(r, job => { ...job, step: "streaming", opened: true }) }.says(0, "")
      else if (answer == "spent") w.settlesPhoto(r, false, "photo_quota_exhausted")
      else if (answer == "misconfigured") w.settlesPhoto(r, false, "photo_request_rejected")
      else w.failsPhoto(r)
  }

  action photoStreams = {
    nondet r = w.runs.keys().filter(r => w.runs.get(r).step == "streaming" and w.runs.get(r).kind == "photo").oneOf()
    nondet event = Set("completes", "completes unmetered", "breaks", "stops").oneOf()
    w' =
      if (event == "completes" or event == "completes unmetered") w.settlesPhoto(r, event == "completes", "completed")
      else w.failsPhoto(r)
  }

  action timePasses = {
    nondet seconds = Set(1, 3, 6, 60, 200, 361, 43000, 43200).oneOf()
    val at = w.now + seconds * SECOND
    all {
      at < w.nextLimit(),
      w' = { ...w, now: at, terra: if (dayOf(at) == dayOf(w.now)) w.terra else 0 }.says(0, ""),
    }
  }

  action timeRunsOut = {
    nondet r = w.runs.keys().oneOf()
    val at = w.nextLimit()
    val moved = { ...w, now: at, terra: if (dayOf(at) == dayOf(w.now)) w.terra else 0 }
    all {
      w.runs.get(r).limit == at,
      w.runs.keys().forall(other => other == r or w.runs.get(other).limit > at),
      w' = if (w.runs.get(r).kind == "photo") moved.failsPhoto(r) else moved.expires(r),
    }
  }

  action step = any {
    promptIsClassified, replyIsAsked, replyIsAsked, providerAnswers, providerAnswers, streamStarts, streamStarts, textArrives,
    streamGoesOn, streamGoesOn, clientLeaves, workerDies, photoIsAsked, photoIsAnswered, photoStreams, timePasses, timeRunsOut,
    timeRunsOut,
  }

  action busyStep = any {
    promptIsClassified, replyIsAsked, replyIsAsked, replyIsAsked, providerAnswers, streamStarts, textArrives, streamGoesOn,
    photoIsAsked, photoIsAnswered, photoStreams, timePasses,
  }

  val working = w.runs.keys().filter(r => w.runs.get(r).kind != "photo")
  val noFallbackAfterText = w.posts.forall(post => not(post.spoken))
  val everyAttemptOnce =
    w.ledger.keys().fold(0, (sum, key) => sum + w.ledger.get(key).attempts) + w.dropped
      + working.fold(0, (sum, r) => sum + w.runs.get(r).tries.length()) == w.sent
  val missingIsKnown =
    w.ledger.keys().fold(0, (sum, key) => sum + w.ledger.get(key).missing)
      == w.outcomes.keys().fold(0, (sum, key) => sum + w.outcomes.get(key))
  val workHoldsASlot = working.forall(r =>
    w.slots.keys().exists(s => w.slots.get(s).owner == r and w.slots.get(s).isLive(w.now)))
  val slotsAreLeased = w.slots.keys().forall(s => w.slots.get(s).until <= w.slots.get(s).taken + LEASE)
  val twoAtOnce = working.size() <= 2
  val oneReplyPerTurn = working.forall(r => working.forall(other =>
    r != other and w.runs.get(r).kind == "respond" and w.runs.get(other).kind == "respond"
      implies w.runs.get(r).item != w.runs.get(other).item))
  val turnsAreBounded = w.turns.keys().forall(turn => w.turns.get(turn).admissions <= TURN_ADMISSIONS)
    and w.turns.keys().filter(turn => w.turns.get(turn).day == 0).size() + w.earlierTurns <= DAILY_TURNS
  val paidIsLast = w.posts.forall(post => post.model == PAID_MUSE or post.model == PAID_DECIDER implies post.freeGone)
  val onePhoto = w.runs.keys().filter(r => w.runs.get(r).kind == "photo").size() <= 1
  val photosAreBounded = w.photos.keys().filter(photo => w.photos.get(photo).day == 0).size() + w.earlierPhotos <= DAILY_PHOTOS
  val safe = and {
    noFallbackAfterText, everyAttemptOnce, missingIsKnown, workHoldsASlot, slotsAreLeased, twoAtOnce, oneReplyPerTurn,
    turnsAreBounded, paidIsLast, onePhoto, photosAreBounded,
  }
}
