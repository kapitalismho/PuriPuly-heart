module issuance {
  type Op = {
    person: str,
    place: str,
    state: str,
    why: str,
    known: bool,
    born: int,
    touched: int,
    attempt: int,
    began: int,
    order: int,
    key: int,
    sent: bool,
    clean: bool,
    cleaner: int,
    claimed: int,
    checked: int,
    offer: str,
    offered: int,
    offeredAt: int,
  }

  type Account = {
    state: str,
    place: str,
    key: int,
    since: int,
    day: int,
    started: bool,
    holder: int,
    beforeOperations: bool,
  }

  type Run = {
    kind: str,
    op: int,
    at: int,
    step: str,
    attempt: int,
    before: int,
    key: int,
    sent: bool,
    after: str,
    queue: List[{ op: int, attempt: int }],
  }

  type Said = { how: str, what: str }

  type World = {
    now: int,
    cap: int,
    ops: int -> Op,
    accounts: str -> Account,
    runs: int -> Run,
    asked: int,
    order: int,
    keys: Set[int],
    made: int,
    source: int -> { op: int, attempt: int },
    travels: Set[{ op: int, attempt: int }],
    told: Set[int],
    acknowledged: Set[int],
    said: Said,
    swept: str,
  }

  pure val MINUTE = 60
  pure val HOUR = 60 * MINUTE
  pure val DAY = 24 * HOUR
  pure val AUTHORITY = HOUR
  pure val LONGEST_CREATION = HOUR
  pure val OFFER = 15 * MINUTE
  pure val STALE = 5 * MINUTE
  pure val CLAIM = 16 * MINUTE
  pure val RETRY = 6 * HOUR
  pure val LOST = 8
  pure val MOST_ATTEMPTS = 5
  pure val LONGEST_RUN = 15 * MINUTE
  pure val START = 12 * HOUR

  pure val DISCORD = Set("dana", "dave")
  pure val QQ = Set("quinn", "quy")
  pure val PEOPLE = DISCORD.union(QQ)
  pure val PLACES = Set("home", "work")
  pure val OPS = 1.to(4)

  pure val FREE: Account = {
    state: "free", place: "", key: 0, since: 0, day: 0, started: false, holder: 0, beforeOperations: false,
  }

  var w: World

  pure def isDiscord(person: str): bool = DISCORD.contains(person)

  pure def dayOf(at: int): int = at / DAY

  pure def says(world: World, how: str, what: str): World = { ...world, said: { how: how, what: what } }

  pure def ends(world: World, r: int, how: str, what: str): World =
    { ...world, runs: world.runs.keys().exclude(Set(r)).mapBy(other => world.runs.get(other)) }.says(how, what)

  pure def tells(world: World, r: int): World =
    world.ends(r, "state", world.ops.get(world.runs.get(r).op).state)

  pure def edits(world: World, o: int, edit: (Op) => Op): World = { ...world, ops: world.ops.setBy(o, edit) }

  pure def holds(world: World, person: str, account: Account): World =
    { ...world, accounts: world.accounts.set(person, account) }

  pure def goes(world: World, r: int, step: str): World =
    { ...world, runs: world.runs.setBy(r, job => { ...job, step: step }) }

  pure def hasExpired(op: Op, at: int): bool = at >= op.born + AUTHORITY

  pure def offerLives(op: Op, at: int): bool =
    op.offer == "acknowledged" or (op.offer == "pending" and op.offeredAt + OFFER >= at)

  pure def isUnsettled(op: Op): bool = op.attempt > 0 and or { not(op.clean), op.cleaner > 0, op.sent }

  pure def rivals(world: World, o: int): Set[int] =
    world.ops.keys().filter(other => other != o and world.ops.get(other).person == world.ops.get(o).person)

  pure def blockers(world: World, o: int): Set[int] =
    world.rivals(o).filter(other => {
      val op = world.ops.get(other)
      and {
        op.place == world.ops.get(o).place,
        op.offer == "pending" or op.offer == "acknowledged",
        op.state != "FAILED",
      }
    })

  pure def mayStart(world: World, o: int, at: int): bool = {
    val op = world.ops.get(o)
    and {
      Set("AUTHENTICATED", "ISSUE_READY", "RETRY_READY").contains(op.state),
      not(op.hasExpired(at)),
      not(op.isUnsettled()),
      op.offer != "pending",
      op.offer != "acknowledged",
      world.rivals(o).forall(other => not(world.ops.get(other).isUnsettled())),
    }
  }

  pure def issuedOn(world: World, day: int): Set[str] =
    PEOPLE.filter(person => world.accounts.get(person).state != "free" and world.accounts.get(person).day == day)

  pure def starts(world: World, r: int): World = {
    val job = world.runs.get(r)
    val attempt = world.ops.get(job.op).attempt + 1
    { ...world,
      order: world.order + 1,
      runs: world.runs.set(r, { ...job, step: "started", attempt: attempt, before: attempt - 1, key: 0 }),
    }.edits(job.op, op => {
      ...op, state: "CREATING", why: op.why, attempt: attempt, touched: job.at, began: job.at, order: world.order + 1,
      key: 0, sent: false, clean: false, cleaner: 0, claimed: 0, checked: -1,
    })
  }

  pure def expires(world: World, o: int, at: int): World =
    world.edits(o, op =>
      if (op.state == "ACTIVE" or op.state == "FAILED") op
      else { ...op, state: "FAILED", why: "authorization_expired", touched: at })

  pure def enters(world: World, r: int): World = {
    val o = world.runs.get(r).op
    val blocking = world.blockers(o)
    if (blocking != Set()) world.ends(r, "other", world.ops.get(blocking.fold(0, (last, other) =>
      if (last == 0 or world.ops.get(other).offeredAt > world.ops.get(last).offeredAt) other else last)).state)
    else if (world.mayStart(o, world.runs.get(r).at)) world.starts(r)
    else world.tells(r)
  }

  pure def opens(world: World, job: Run): World = {
    val r = world.asked + 1
    { ...world, asked: r, runs: world.runs.put(r, job) }
  }

  pure def asks(world: World, o: int, person: str, place: str): World = {
    val r = world.asked + 1
    val opened = world.opens({
      kind: "issue", op: o, at: world.now, step: "asked", attempt: 0, before: 0, key: 0, sent: false,
      after: "", queue: [],
    })
    if (not(person.isDiscord()) and Set("delivering", "active", "stuck").contains(world.accounts.get(person).state))
      opened.ends(r, "refused", "qq_lifetime_used")
    else if (not(world.ops.keys().contains(o)))
      { ...opened, ops: opened.ops.put(o, {
        person: person, place: place, state: "AUTHENTICATED", why: "", known: false, born: world.now, touched: world.now,
        attempt: 0, began: 0, order: 0, key: 0, sent: false, clean: false, cleaner: 0, claimed: 0, checked: -1,
        offer: "none", offered: 0, offeredAt: 0,
      }) }.enters(r)
    else {
      val op = world.ops.get(o)
      if (op.state == "FAILED")
        opened.ends(r, "refused", if (op.why == "authorization_expired") "expired" else "unknown")
      else if (op.hasExpired(world.now)) opened.expires(o, world.now).ends(r, "refused", "expired")
      else if (op.state == "AUTHENTICATED")
        opened.edits(o, was => { ...was, state: "ISSUE_READY", touched: world.now }).enters(r)
      else if (op.state == "ISSUE_READY" or op.state == "RETRY_READY") opened.enters(r)
      else opened.tells(r)
    }
  }

  pure def isUntouched(op: Op, job: Run): bool = and {
    op.attempt == job.attempt,
    Set("CREATING", "CREATE_UNKNOWN").contains(op.state),
    op.key == 0,
    not(op.sent),
    not(op.clean),
    op.cleaner == 0,
  }

  pure def restores(world: World, r: int, terminal: bool): World = {
    val job = world.runs.get(r)
    world.edits(job.op, op =>
      if (not(op.isUntouched(job))) op
      else if (terminal)
        { ...op, state: "FAILED", why: "terminal_provider_failure", clean: true, touched: job.at }
      else
        { ...op, state: "RETRY_READY", why: "", attempt: job.before, clean: job.before > 0, touched: job.at })
  }

  pure def refuses(world: World, r: int, what: str): World = {
    val job = world.runs.get(r)
    val lifetime = what == "qq_lifetime_used"
    val terminal = lifetime or Set("discord_lifetime_used", "hardware_duplicate", "installation_binding_mismatch").contains(what)
    val restored = world.restores(r, terminal)
    if (lifetime and job.kind == "resume") restored.tells(r) else restored.ends(r, "refused", what)
  }

  pure def reserved(world: World, r: int, person: str, account: Account): World =
    world.goes(r, "reserved").holds(person, account)

  pure def neighbours(world: World, o: int): Set[str] = {
    val op = world.ops.get(o)
    DISCORD.filter(person => and {
      person != op.person,
      world.accounts.get(person).state != "free",
      world.accounts.get(person).place == op.place,
    })
  }

  pure def reservesDiscord(world: World, r: int): World = {
    val job = world.runs.get(r)
    val person = world.ops.get(job.op).person
    val remembered =
      if (job.kind == "issue") world.edits(job.op, op => { ...op, known: true, touched: job.at }) else world
    if (world.accounts.get(person).state != "free") remembered.refuses(r, "discord_lifetime_used")
    else if (world.neighbours(job.op) != Set()) remembered.refuses(r, "hardware_duplicate")
    else if (world.issuedOn(dayOf(job.at)).size() >= world.cap) remembered.refuses(r, "global_cap_reached")
    else remembered.reserved(r, person, {
      state: "reserved", place: world.ops.get(job.op).place, key: 0, since: job.at, day: dayOf(job.at), started: false,
      holder: if (job.kind == "issue") r else 0, beforeOperations: false,
    })
  }

  pure def reservesDiscordAgain(world: World, r: int): World = {
    val job = world.runs.get(r)
    val op = world.ops.get(job.op)
    val account = world.accounts.get(op.person)
    val reopened = { ...account, state: "reserved", holder: 0, day: dayOf(account.since) }
    if (account.state == "free" or account.place != op.place) {
      if (world.neighbours(job.op) != Set()) world.refuses(r, "installation_binding_mismatch")
      else world.reservesDiscord(r)
    }
    else if (account.state == "active") world.refuses(r, "discord_lifetime_used")
    else if (account.key != 0) world.ends(r, "odd", "an account keeps the key of a settled attempt")
    else if (world.issuedOn(dayOf(job.at)).exclude(Set(op.person)).size() >= world.cap)
      world.holds(op.person, reopened).refuses(r, "global_cap_reached")
    else world.reserved(r, op.person, { ...reopened, since: job.at, day: dayOf(job.at) })
  }

  pure def reservesQq(world: World, r: int): World = {
    val job = world.runs.get(r)
    val op = world.ops.get(job.op)
    val account = world.accounts.get(op.person)
    val fresh = {
      state: "reserved", place: op.place, key: 0, since: job.at, day: dayOf(job.at), started: false, holder: r,
      beforeOperations: false,
    }
    if (account.state == "free") world.reserved(r, op.person, fresh)
    else if (account.state != "reserved") world.refuses(r, "qq_lifetime_used")
    else if (job.at - account.since < OFFER) world.refuses(r, "qq_already_issuing")
    else if (account.key != 0) world.holds(op.person, { ...account, state: "stuck" }).refuses(r, "qq_lifetime_used")
    else if (account.started) world.refuses(r, "qq_lifetime_used")
    else world.reserved(r, op.person, fresh)
  }

  pure def reserves(world: World, r: int): World = {
    val job = world.runs.get(r)
    if (not(world.ops.get(job.op).person.isDiscord())) world.reservesQq(r)
    else if (job.kind == "issue") world.reservesDiscord(r)
    else world.reservesDiscordAgain(r)
  }

  pure def isCurrent(op: Op, job: Run): bool = op.attempt == job.attempt and op.cleaner == 0

  pure def reservation(world: World, r: int, started: bool): bool = {
    val account = world.accounts.get(world.ops.get(world.runs.get(r).op).person)
    and { account.state == "reserved", account.holder == r, account.key == 0, account.started == started }
  }

  pure def withdraws(world: World, r: int, refused: bool): World = {
    val person = world.ops.get(world.runs.get(r).op).person
    if (and {
      not(person.isDiscord()), world.reservation(r, false) or (refused and world.reservation(r, true)),
    }) world.holds(person, FREE) else world
  }

  pure def isSettled(op: Op, job: Run): bool =
    op.attempt > job.attempt or (op.attempt == job.attempt and op.clean)

  pure def records(world: World, r: int, key: int): World = {
    val job = world.runs.get(r)
    world.edits(job.op, op =>
      if (and {
        op.isCurrent(job), not(op.clean), op.key == 0 or op.key == key,
        Set("CREATING", "CREATE_UNKNOWN", "CLEANUP_REQUIRED", "FAILED").contains(op.state),
      }) { ...op, key: key } else op)
  }

  pure def hasRecorded(world: World, r: int, key: int): bool = {
    val job = world.runs.get(r)
    val op = world.ops.get(job.op)
    and {
      op.isCurrent(job), not(op.clean), op.key == key,
      Set("CREATING", "CREATE_UNKNOWN", "CLEANUP_REQUIRED", "FAILED").contains(op.state),
    }
  }

  pure def forgets(world: World, r: int): World = {
    val job = world.runs.get(r)
    world.edits(job.op, op =>
      if (op.isCurrent(job) and op.state == "CREATING") { ...op, state: "CREATE_UNKNOWN", touched: job.at } else op)
  }

  pure def sticks(world: World, r: int): World = {
    val job = world.runs.get(r)
    val person = world.ops.get(job.op).person
    val account = world.accounts.get(person)
    if (and {
      person.isDiscord(), account.state == "reserved", account.key == 0, account.place == world.ops.get(job.op).place,
      account.holder == (if (job.kind == "issue") r else 0), world.blockers(job.op) == Set(),
    }) world.holds(person, { ...account, state: "stuck" }) else world
  }

  pure def mayClean(op: Op, attempt: int, at: int, scheduled: bool): bool = and {
    op.attempt == attempt,
    attempt > 0,
    not(op.clean),
    Set("CREATE_UNKNOWN", "RECONCILING", "CLEANUP_REQUIRED", "DELIVERY_PENDING", "FAILED").contains(op.state),
    if (op.cleaner > 0) op.claimed + CLAIM <= at
    else not(scheduled) or op.checked < 0 or op.checked + RETRY <= at,
    not(op.offerLives(at)),
  }

  pure def cleans(world: World, r: int, o: int, after: str): World = {
    val job = world.runs.get(r)
    val op = world.ops.get(o)
    { ...world, runs: world.runs.set(r, {
      ...job, op: o, step: "cleaning", attempt: op.attempt, key: op.key, sent: op.sent, after: after,
    }) }.edits(o, was => {
      ...was, cleaner: r, claimed: job.at, checked: job.at, touched: job.at,
      state: if (was.state == "FAILED") "FAILED" else "RECONCILING",
      offer: if (was.offer == "none") "none" else "expired",
    })
  }

  pure def gaveUp(world: World, r: int, key: int): World = {
    val job = world.runs.get(r)
    val op = world.ops.get(job.op)
    val left = if (key == 0 and op.state != "RETRY_READY") world.sticks(r) else world
    left.withdraws(r, false).ends(r, "refused", "internal_error")
  }

  pure def fails(world: World, r: int, key: int, refused: bool): World = {
    val job = world.runs.get(r)
    val unknown = (if (key == 0) world else world.records(r, key)).forgets(r)
    if (refused) {
      val failed = unknown.edits(job.op, op =>
        if (op.isCurrent(job) and op.state != "ACTIVE" and op.state != "FAILED")
          { ...op, state: "FAILED", why: "terminal_provider_failure", touched: job.at }
        else op)
      if (job.kind == "resume") failed.tells(r)
      else failed.withdraws(r, true).ends(r, "refused", "internal_error")
    }
    else if (job.kind == "resume") unknown.sticks(r).withdraws(r, false).tells(r)
    else if (unknown.ops.get(job.op).mayClean(job.attempt, job.at, false)) {
      val cleaning = unknown.cleans(r, job.op, "gives up")
      { ...cleaning, runs: cleaning.runs.setBy(r, was => { ...was, before: key }) }
    }
    else unknown.gaveUp(r, key)
  }

  pure def losesReservation(world: World, r: int): World = {
    val job = world.runs.get(r)
    val op = world.ops.get(job.op)
    if (op.isUntouched(job)) {
      val restored = world.restores(r, false)
      if (job.kind == "resume") restored.tells(r) else restored.ends(r, "refused", "internal_error")
    }
    else world.fails(r, 0, false)
  }

  pure def sends(world: World, r: int): World = {
    val job = world.runs.get(r)
    val op = world.ops.get(job.op)
    val own = PEOPLE.filter(person => person == op.person and world.accounts.get(person).holder == r)
    val full = world.issuedOn(dayOf(job.at)).exclude(own).size() >= world.cap
    if (not(op.person.isDiscord()) and full) world.withdraws(r, false).refuses(r, "global_cap_reached")
    else if (not(op.person.isDiscord()) and (op.isSettled(job) or not(world.reservation(r, false))))
      world.losesReservation(r)
    else {
      val account = world.accounts.get(op.person)
      val begun =
        if (op.person.isDiscord()) world else world.holds(op.person, { ...account, started: true })
      if (op.isUntouched(job) and op.state == "CREATING")
        begun.edits(job.op, was => { ...was, sent: true }).goes(r, "sending")
      else begun.fails(r, 0, false)
    }
  }

  pure def makes(world: World, o: int, attempt: int): World = {
    val key = world.made + 1
    { ...world, made: key, keys: world.keys.union(Set(key)), source: world.source.put(key, { op: o, attempt: attempt }) }
  }

  pure def receives(world: World, r: int): World = {
    val job = world.runs.get(r)
    val made = if (job.key == 0) world.makes(job.op, job.attempt) else world
    val key = if (job.key == 0) made.made else job.key
    val noted = made.edits(job.op, op =>
      if (op.attempt == job.attempt and op.sent) { ...op, sent: false, key: key } else op)
    val person = world.ops.get(job.op).person
    val account = world.accounts.get(person)
    if (not(person.isDiscord()) and not(world.reservation(r, true))) noted.fails(r, key, false)
    else {
      val attached =
        if (person.isDiscord()) noted else noted.holds(person, { ...account, key: key })
      if (attached.hasRecorded(r, key))
        { ...attached, runs: attached.runs.setBy(r, was => { ...was, key: key, step: "guarding" }) }
      else attached.fails(r, key, false)
    }
  }

  pure def isRejected(world: World, r: int): World = {
    val job = world.runs.get(r)
    world
      .edits(job.op, op => if (op.attempt == job.attempt) { ...op, sent: false } else op)
      .fails(r, 0, true)
  }

  pure def promises(world: World, r: int): World = {
    val job = world.runs.get(r)
    val op = world.ops.get(job.op)
    val account = world.accounts.get(op.person)
    val owned =
      if (op.person.isDiscord()) and {
        account.key == 0, account.place == op.place, job.kind == "resume" or account.holder == r,
      }
      else account.key == job.key and account.holder == r
    val unclaimed = and {
      op.isCurrent(job), op.key == job.key, not(op.clean), op.state == "CREATING" or op.state == "FAILED",
    }
    if (account.state == "reserved" and owned and unclaimed)
      world.holds(op.person, { ...account, state: "delivering", key: job.key, day: dayOf(job.at) }).goes(r, "delivering")
    else world.fails(r, job.key, false)
  }

  pure def delivers(world: World, r: int): World = {
    val job = world.runs.get(r)
    val op = world.ops.get(job.op)
    if (op.isCurrent(job) and op.state == "CREATING" and op.key == job.key)
      world
        .edits(job.op, was => { ...was, offer: "pending", offered: job.key, offeredAt: job.at })
        .goes(r, "settling")
    else world.fails(r, job.key, false)
  }

  pure def settles(world: World, r: int): World = {
    val job = world.runs.get(r)
    val op = world.ops.get(job.op)
    if (op.isCurrent(job) and op.state == "CREATING")
      { ...world, told: world.told.union(Set(job.key)) }
        .edits(job.op, was => { ...was, state: "DELIVERY_PENDING", touched: job.at })
        .ends(r, "key", "")
    else if (job.kind == "resume") world.tells(r)
    else world.fails(r, job.key, false)
  }

  pure def startsAgain(world: World, r: int): World = {
    val job = world.runs.get(r)
    val op = world.ops.get(job.op)
    if (op.person.isDiscord() and not(op.known))
      world.edits(job.op, was => {
        ...was, state: "FAILED", why: "terminal_provider_failure", touched: job.at,
      }).tells(r)
    else if (world.mayStart(job.op, job.at)) world.starts(r)
    else world.tells(r)
  }

  pure def sweepsOn(world: World, r: int): World = {
    val job = world.runs.get(r)
    val due = job.queue.select(entry => world.ops.get(entry.op).mayClean(entry.attempt, job.at, true))
    if (due.length() == 0) world.ends(r, "swept", "").releases(job)
    else {
      val o = due.head().op
      { ...world, runs: world.runs.set(r, { ...job, queue: due.tail() }) }.cleans(r, o, "next")
    }
  }

  pure def releases(world: World, job: Run): World =
    if (job.kind != "midnight") world
    else {
      def settled(person) = world.ops.keys().filter(o => world.ops.get(o).person == person)
        .forall(o => world.ops.get(o).state == "FAILED" and not(world.ops.get(o).isUnsettled()))
      def failed(person) = world.ops.keys().exists(o => {
        val op = world.ops.get(o)
        and {
          op.person == person, op.place == world.accounts.get(person).place, op.state == "FAILED", op.attempt > 0,
          op.born <= world.accounts.get(person).since,
        }
      })
      { ...world, swept: "midnight", accounts: PEOPLE.mapBy(person => {
        val account = world.accounts.get(person)
        if (and {
          person.isDiscord(), account.state == "reserved" or account.state == "stuck", account.key == 0,
          failed(person), settled(person),
        }) FREE else account
      }) }
    }

  pure def cleaned(world: World, r: int, works: bool): World = {
    val job = world.runs.get(r)
    val op = world.ops.get(job.op)
    val found = world.keys.filter(key => world.source.get(key) == { op: job.op, attempt: job.attempt })
    val key = if (job.key != 0) job.key else found.fold(0, (last, one) => one)
    val clean = works and or { key != 0, not(job.sent), op.began + LONGEST_CREATION <= job.at }
    val account = world.accounts.get(op.person)
    val owned = or {
      key != 0 and account.key == key,
      not(op.person.isDiscord()) and account.key == 0,
    }
    val after =
      if (clean) { ...world, keys: world.keys.exclude(Set(key)) }
        .holds(op.person,
          if (Set("reserved", "delivering", "stuck").contains(account.state) and owned) FREE else account)
        .edits(job.op, was => {
          ...was, clean: true, cleaner: 0, sent: false, key: key, touched: job.at,
          state: if (was.state == "RECONCILING" and not(was.hasExpired(job.at))) "RETRY_READY" else was.state,
        })
      else world.edits(job.op, was => {
        ...was, cleaner: 0, touched: job.at, state: if (was.state == "FAILED") "FAILED" else "CLEANUP_REQUIRED",
      })
    if (job.after == "next") after.sweepsOn(r)
    else if (job.after == "gives up") after.gaveUp(r, job.before)
    else if (job.after == "tells" or after.ops.get(job.op).state != "RETRY_READY") after.tells(r)
    else after.startsAgain(r)
  }

  pure def resumes(world: World, o: int): World = {
    val r = world.asked + 1
    val op = world.ops.get(o)
    val at = world.now
    val opened = world.opens({
      kind: "resume", op: o, at: at, step: "asked", attempt: op.attempt, before: 0, key: 0, sent: false,
      after: "", queue: [],
    })
    val stale = opened.edits(o, was =>
      if (was.cleaner == 0) {
        ...was, state: "CREATE_UNKNOWN", touched: at, offer: if (was.offer == "pending") "expired" else was.offer,
      }
      else was)
    val lost = op.attempt < MOST_ATTEMPTS and at - op.offeredAt >= LOST
    if (op.state == "FAILED") opened.tells(r)
    else if (op.hasExpired(at)) {
      val expired = opened.expires(o, at)
      expired.ends(r, "expired", expired.ops.get(o).state)
    }
    else if (world.blockers(o) != Set()) opened.tells(r)
    else if (Set("CREATE_UNKNOWN", "RECONCILING", "CLEANUP_REQUIRED").contains(op.state)) {
      if (op.mayClean(op.attempt, at, false)) opened.cleans(r, o, "goes on") else opened.tells(r)
    }
    else if (op.state == "DELIVERY_PENDING") {
      if (op.offer == "acknowledged") opened.edits(o, was => { ...was, state: "ACTIVE", why: "", touched: at }).tells(r)
      else if (op.offer == "pending" and op.offeredAt + OFFER > at) {
        if (lost) stale.cleans(r, o, "tells") else opened.tells(r)
      }
      else if (stale.ops.get(o).mayClean(op.attempt, at, false)) stale.cleans(r, o, "goes on")
      else stale.tells(r)
    }
    else if (Set("AUTHENTICATED", "ISSUE_READY", "RETRY_READY").contains(op.state)) opened.startsAgain(r)
    else opened.tells(r)
  }

  pure def isAsked(world: World, o: int): World = {
    val op = world.ops.get(o)
    if (op.state == "FAILED") world.says("state", "FAILED")
    else if (op.hasExpired(world.now)) {
      val expired = world.expires(o, world.now)
      expired.says("expired", expired.ops.get(o).state)
    }
    else world.says("state", op.state)
  }

  pure def acknowledges(world: World, key: int, halfway: bool): World = {
    val o = world.source.get(key).op
    val op = world.ops.get(o)
    val account = world.accounts.get(op.person)
    val activated = world.edits(o, was => { ...was, state: "ACTIVE", why: "", touched: world.now })
    if (op.offered != key or op.offer == "expired") world.says("refused", "delivery_ack_expired")
    else if (op.offer == "acknowledged")
      (if (op.state == "ACTIVE") world else activated).says("acknowledged", "already_acknowledged")
    else if (world.now > op.offeredAt + OFFER) world.says("refused", "delivery_ack_expired")
    else if (or {
      account.state != "delivering", account.key != key, op.cleaner > 0,
      not(Set("DELIVERY_PENDING", "FAILED").contains(op.state)),
    }) world.says("odd", "an offer lives without its account or operation")
    else { ...(if (halfway) world else activated), acknowledged: world.acknowledged.union(Set(key)) }
      .edits(o, was => { ...was, offer: "acknowledged" })
      .holds(op.person, { ...account, state: "active" })
      .says("acknowledged", if (halfway) "" else "acknowledged")
  }

  pure def isBefore(world: World, one: int, other: int): bool = {
    val a = world.ops.get(one)
    val b = world.ops.get(other)
    val first = if (a.checked < 0) a.began else a.checked
    val second = if (b.checked < 0) b.began else b.checked
    first < second or (first == second and a.order < b.order)
  }

  pure def sweeps(world: World, kind: str): World = {
    val r = world.asked + 1
    val at = world.now
    val opened = world.opens({
      kind: kind, op: 0, at: at, step: "asked", attempt: 0, before: 0, key: 0, sent: false,
      after: "next", queue: [],
    })
    val aged = { ...opened, ops: opened.ops.keys().mapBy(o => {
      val op = opened.ops.get(o)
      if (op.offer == "acknowledged" and op.state != "ACTIVE") { ...op, state: "ACTIVE", why: "", touched: at }
      else if (op.state != "ACTIVE" and op.state != "FAILED" and op.hasExpired(at))
        { ...op, state: "FAILED", why: "authorization_expired", touched: at }
      else if (op.state == "CREATING" and op.touched + STALE <= at and op.cleaner == 0)
        { ...op, state: "CREATE_UNKNOWN", touched: at }
      else op
    }) }
    val due = aged.ops.keys().filter(o => aged.ops.get(o).mayClean(aged.ops.get(o).attempt, at, true))
    val queue = due.fold([], (sorted, o) =>
      sorted.select(other => aged.isBefore(other, o)).append(o)
        .concat(sorted.select(other => aged.isBefore(o, other))))
    { ...aged, runs: aged.runs.setBy(r, job => {
      ...job, queue: queue.foldl([], (entries, o) => entries.append({ op: o, attempt: aged.ops.get(o).attempt })),
    }) }.sweepsOn(r)
  }

  pure def mayWait(world: World, seconds: int): bool =
    world.runs.keys().forall(r => world.now + seconds - world.runs.get(r).at <= LONGEST_RUN)

  pure val OLD_DISCORD = { ...FREE, state: "reserved", place: "home", beforeOperations: true }
  pure val OLD_QQ = { ...FREE, state: "reserved", since: START - OFFER + 10, beforeOperations: true }

  action init = {
    nondet most = Set(1, 2, 4).oneOf()
    nondet left = Set(
      Map(), Map("dana" -> OLD_DISCORD), Map("quinn" -> OLD_QQ), Map("quinn" -> { ...OLD_QQ, started: true })
    ).oneOf()
    w' = {
      now: START, cap: most, ops: Map(), runs: Map(), asked: 0, order: 0,
      accounts: PEOPLE.mapBy(person => if (left.keys().contains(person)) left.get(person) else FREE),
      keys: Set(), made: 0, source: Map(), travels: Set(), told: Set(), acknowledged: Set(),
      said: { how: "none", what: "" }, swept: "",
    }
  }

  action becomes(world: World): bool = w' = { ...world, swept: if (world.swept == w.swept) "" else world.swept }

  action asksFor(people: Set[str]): bool = {
    nondet o = OPS.oneOf()
    nondet person = people.oneOf()
    nondet place = PLACES.oneOf()
    all {
      w.runs.keys().size() < 3,
      o == 1 or w.ops.keys().contains(o - 1),
      w.ops.keys().contains(o) implies w.ops.get(o).person == person and w.ops.get(o).place == place,
      becomes(w.asks(o, person, place)),
    }
  }

  action keyIsAsked = asksFor(PEOPLE)

  action runGoesOn = {
    nondet r = w.runs.keys().oneOf()
    val step = w.runs.get(r).step
    all {
      Set("started", "reserved", "promising", "delivering", "settling").contains(step),
      becomes(
        if (step == "started") w.reserves(r)
        else if (step == "reserved") w.sends(r)
        else if (step == "promising") w.promises(r)
        else if (step == "delivering") w.delivers(r)
        else w.settles(r)),
    }
  }

  action keyIsMade = {
    nondet r = w.runs.keys().oneOf()
    all { w.runs.get(r).step == "sending", becomes(w.receives(r)) }
  }

  action keyShows = {
    nondet r = w.runs.keys().oneOf()
    val job = w.runs.get(r)
    val shown = w.makes(job.op, job.attempt)
    all {
      job.step == "sending",
      job.key == 0,
      becomes({ ...shown, runs: shown.runs.setBy(r, was => { ...was, key: shown.made }) }),
    }
  }

  action keyIsRejected = {
    nondet r = w.runs.keys().oneOf()
    all { w.runs.get(r).step == "sending", w.runs.get(r).key == 0, becomes(w.isRejected(r)) }
  }

  action keyReplyIsLost = {
    nondet r = w.runs.keys().oneOf()
    nondet arrives = Set("now", "later", "never").oneOf()
    val job = w.runs.get(r)
    all {
      job.step == "sending",
      job.key != 0 implies arrives == "never",
      becomes(
        (if (arrives == "now") w.makes(job.op, job.attempt)
         else if (arrives == "later") { ...w, travels: w.travels.union(Set({ op: job.op, attempt: job.attempt })) }
         else w).fails(r, 0, false)),
    }
  }

  action lateKeyIsMade = {
    nondet request = w.travels.oneOf()
    all {
      w.now < w.ops.get(request.op).began + LONGEST_CREATION,
      becomes({ ...w, travels: w.travels.exclude(Set(request)) }.makes(request.op, request.attempt)),
    }
  }

  action guardrailAnswers = guardrailSays(Set(true, false))

  action guardrailSays(answers: Set[bool]): bool = {
    nondet r = w.runs.keys().oneOf()
    nondet works = answers.oneOf()
    all {
      w.runs.get(r).step == "guarding",
      becomes(if (works) w.goes(r, "promising") else w.fails(r, w.runs.get(r).key, false)),
    }
  }

  action cleanupAnswers = cleanupSays(Set(true, false))

  action cleanupSays(answers: Set[bool]): bool = {
    nondet r = w.runs.keys().oneOf()
    nondet works = answers.oneOf()
    all { w.runs.get(r).step == "cleaning", becomes(w.cleaned(r, works)) }
  }

  action runDies = {
    nondet r = w.runs.keys().oneOf()
    nondet reached = Set(true, false).oneOf()
    val job = w.runs.get(r)
    val gone = if (not(reached)) w
      else if (job.step == "sending") w.makes(job.op, job.attempt)
      else if (job.step == "cleaning" and job.key != 0) { ...w, keys: w.keys.exclude(Set(job.key)) }
      else w
    all {
      reached implies or { job.step == "sending" and job.key == 0, job.step == "cleaning" and job.key != 0 },
      becomes(gone.ends(r, "died", "")),
    }
  }

  action resumeIsAsked = {
    nondet o = w.ops.keys().oneOf()
    all { w.runs.keys().size() < 3, becomes(w.resumes(o)) }
  }

  action appReturns = {
    nondet seconds = Set(0, 10).oneOf()
    nondet person = Set("dave", "quinn").oneOf()
    all {
      w.runs.keys().size() == 0,
      if (w.ops.keys().size() == 0) becomes(w.asks(1, person, "work"))
      else becomes({ ...w, now: w.now + seconds }.resumes(1)),
    }
  }

  action statusIsAsked = {
    nondet o = w.ops.keys().oneOf()
    becomes(w.isAsked(o))
  }

  action keyIsAcknowledged = {
    nondet key = w.told.oneOf()
    nondet halfway = Set(true, false).oneOf()
    all {
      halfway implies not(w.acknowledged.contains(key)),
      halfway implies w.acknowledges(key, true).acknowledged.contains(key),
      becomes(w.acknowledges(key, halfway)),
    }
  }

  action cronRuns = all {
    w.now % DAY >= 60,
    w.runs.keys().forall(r => Set("issue", "resume").contains(w.runs.get(r).kind)),
    becomes(w.sweeps("cron")),
  }

  action timePasses = passes(Set(10, STALE + 1, OFFER, OFFER + 1, CLAIM, AUTHORITY, RETRY))

  action passes(lengths: Set[int]): bool = {
    nondet seconds = lengths.oneOf()
    all { w.mayWait(seconds), becomes({ ...w, now: w.now + seconds }.says("none", "")) }
  }

  action asksAtNight = {
    val o = w.ops.keys().size() + 1
    all {
      w.cap == 1,
      PEOPLE.forall(person => not(w.accounts.get(person).beforeOperations)),
      o <= 2,
      becomes({ ...w, now: DAY - OFFER }.asks(o, if (o == 1) "dana" else "dave", if (o == 1) "home" else "work")),
    }
  }

  action dayTurns = all {
    w.now < DAY,
    w.runs.keys().size() == 0,
    w.ops.keys().filter(o => w.ops.get(o).state == "RETRY_READY").size() == 2,
    passes(Set(OFFER)),
  }

  action dayEnds = {
    val midnight = (dayOf(w.now) + 1) * DAY
    all {
      w.runs.keys().size() == 0,
      midnight - w.now > STALE,
      becomes({ ...w, now: midnight }.sweeps("midnight")),
    }
  }

  action step = any {
    keyIsAsked, keyIsAsked, runGoesOn, runGoesOn, runGoesOn, runGoesOn, keyIsMade, keyIsMade, keyIsRejected, keyReplyIsLost,
    lateKeyIsMade, guardrailAnswers, guardrailAnswers, cleanupAnswers, cleanupAnswers, runDies, resumeIsAsked, resumeIsAsked,
    statusIsAsked, keyIsAcknowledged, cronRuns, cronRuns, timePasses, dayEnds,
  }

  action crowdedStep = any {
    keyIsAsked, keyIsAsked, keyIsAsked, runGoesOn, runGoesOn, runGoesOn, runGoesOn, runGoesOn, runGoesOn, keyIsMade, keyIsMade,
    guardrailAnswers, keyIsAcknowledged, resumeIsAsked, cleanupAnswers,
  }

  action troubledStep = any {
    keyIsAsked, runGoesOn, runGoesOn, runGoesOn, runGoesOn, keyIsMade, keyReplyIsLost, keyReplyIsLost, keyIsRejected, lateKeyIsMade,
    guardrailAnswers, cleanupAnswers, cleanupAnswers, runDies, resumeIsAsked, resumeIsAsked, cronRuns, cronRuns, cronRuns,
    timePasses, timePasses, dayEnds, dayEnds, keyIsAcknowledged,
  }

  action slowStep = any {
    asksFor(Set("dana", "quinn")), asksFor(Set("dana", "quinn")), runGoesOn, runGoesOn, runGoesOn, keyShows, keyIsMade,
    guardrailAnswers, cleanupAnswers, runDies, resumeIsAsked, resumeIsAsked, keyReplyIsLost, cronRuns, cronRuns,
    passes(Set(10, STALE + 1)), passes(Set(STALE + 1, OFFER)), keyIsAcknowledged, dayEnds,
  }

  action offeredStep = any {
    asksFor(Set("dana", "quinn")), runGoesOn, runGoesOn, runGoesOn, keyIsMade, guardrailSays(Set(true)), keyIsAcknowledged,
    keyIsAcknowledged, passes(Set(10, OFFER)), passes(Set(OFFER, OFFER + 1)), resumeIsAsked, cleanupAnswers, cronRuns,
  }

  action nightStep = any {
    asksAtNight, dayTurns, all { w.now >= DAY, resumeIsAsked }, runGoesOn, runGoesOn, keyIsMade,
    guardrailSays(Set(w.now >= DAY)), cleanupSays(Set(true)),
  }

  action lostStep = any { appReturns, runGoesOn, keyIsMade, guardrailSays(Set(true)), cleanupSays(Set(true)) }

  val keysOf = PEOPLE.mapBy(person => w.keys.filter(key => w.ops.get(w.source.get(key).op).person == person))

  val acknowledgedKeyStays = w.acknowledged.subseteq(w.keys)
  val everyKeyIsOwned = w.keys.forall(key => {
    val op = w.ops.get(w.source.get(key).op)
    and {
      op.attempt == w.source.get(key).attempt, not(op.clean),
      op.state == "ACTIVE" implies w.acknowledged.contains(key),
    }
  })
  val oneKeyEach = PEOPLE.forall(person => keysOf.get(person).size() <= 1)
  val capHolds = w.issuedOn(dayOf(w.now)).filter(person =>
    Set("delivering", "active").contains(w.accounts.get(person).state)).size() <= w.cap
  val freeMeansNoKey = PEOPLE.forall(person => w.accounts.get(person).state == "free" implies and {
    keysOf.get(person) == Set(),
    w.ops.keys().forall(o => w.ops.get(o).person == person implies not(w.ops.get(o).isUnsettled() and w.ops.get(o).sent)),
  })
  val isLocked = PEOPLE.mapBy(person => {
    val account = w.accounts.get(person)
    or {
      account.state == "delivering",
      account.state == "stuck",
      account.state == "reserved" and (person.isDiscord() or account.started),
    }
  })
  val lockedForAReason = w.swept == "midnight" implies PEOPLE.forall(person =>
    isLocked.get(person) implies w.accounts.get(person).beforeOperations or w.ops.keys().exists(o => {
      val op = w.ops.get(o)
      op.person == person and (op.state != "FAILED" or op.isUnsettled())
    }))
  val nothingOdd = w.said.how != "odd"
  val safe = and {
    acknowledgedKeyStays, everyKeyIsOwned, oneKeyEach, capHolds, freeMeansNoKey, lockedForAReason, nothingOdd,
  }

  val lostReplyIsReplaced = w.ops.keys().exists(o => w.ops.get(o).state == "ACTIVE" and w.ops.get(o).attempt > 1)
  val otherIsAnswered = w.said.how == "other"
  val capRefuses = w.said.what == "global_cap_reached"
  val accountIsReleased = w.swept == "midnight" and w.ops.keys().exists(o =>
    w.ops.get(o).attempt > 0 and w.accounts.get(w.ops.get(o).person).state == "free")
  val lateKeyIsCleaned = w.ops.keys().exists(o => w.ops.get(o).clean and w.ops.get(o).key > 0)
}
