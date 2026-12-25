module carrier {
  const KEYS: Set[int]
  const TOPICS: Set[int]
  const TIMES: Set[int]
  const MOST_LINKS: int
  const MOST_GRANTS: int
  const MOST_PENDING: int

  type Frame = { age: int, secret: bool }
  type Link = { key: int, number: int, pending: List[Frame], grant: int, spent: int, dropped: int }
  type Do = { op: str, link: int, grant: int }
  type Heard = { op: str, key: int }

  type Carrier = {
    stage: str,
    left: int,
    progress: int,
    listened: int,
    why: str,
    stable: bool,
    topic: int,
    links: List[Link],
    known: bool,
    numbers: int,
    grants: int,
    failures: int,
    does: List[Do],
    heard: List[Heard],
  }

  pure val NEVER = -1
  pure val HANDOFF = 1000
  pure val STARTUP = 22000
  pure val STOP = 2000
  pure val FAREWELL = 500
  pure val STABLE = 15000

  pure def pause(failures: int): int =
    if (failures == 0) 1000 else if (failures == 1) 2000 else 4000

  var c: Carrier
  var what: str

  pure def order(s: Carrier, op: str, link: int, grant: int): Carrier =
    { ...s, does: s.does.append({ op: op, link: link, grant: grant }) }

  pure def tell(s: Carrier, op: str, key: int): Carrier =
    { ...s, heard: s.heard.append({ op: op, key: key }) }

  pure def isActive(s: Carrier, key: int): bool =
    s.links.indices().exists(i => s.links[i].key == key and s.links[i].dropped == NEVER)

  pure def activeAt(s: Carrier, key: int): int =
    s.links.indices().filter(i => s.links[i].key == key and s.links[i].dropped == NEVER).fold(0, (_, i) => i)

  pure def owes(link: Link): bool = link.pending.indices().exists(i => link.pending[i].secret)

  pure def revoked(s: Carrier, link: Link): Carrier = {
    val one = if (link.spent == 0) s else s.order("revoke", 0, link.spent)
    if (link.grant == 0) one else one.order("revoke", 0, link.grant)
  }

  pure def withdrawAll(s: Carrier, same_room: bool): Carrier =
    s.links.foldl({ ...s, links: [] }, (now, link) =>
      if (not(same_room)) {
        val ordered = now.revoked(link)
        { ...ordered, links: ordered.links.append({ ...link, grant: 0, spent: 0 }) }
      }
      else if (link.grant == 0) { ...now, links: now.links.append(link) }
      else {
        val ordered = now.revoked({ ...link, grant: 0 })
        { ...ordered, links: ordered.links.append({ ...link, grant: 0, spent: link.grant }) }
      })

  pure def disconnectAll(s: Carrier): Carrier =
    s.links.foldl({ ...s, links: [] }, (now, link) => {
      val ordered = now.revoked(link)
      if (link.dropped == NEVER) ordered.tell("disconnected", link.key) else ordered
    })

  pure def failing(s: Carrier, why: str): Carrier =
    if (s.stage == "running")
      { ...s, stage: "failing", why: why, stable: s.progress == 3 and s.listened >= STABLE }
        .order("kill", 0, 0).disconnectAll()
    else if (s.stage == "farewell") { ...s, stage: "dying" }.disconnectAll().order("kill", 0, 0)
    else s

  pure def cutOff(s: Carrier, same_room: bool): Carrier = {
    val later = s.withdrawAll(same_room)
    if (later.links.indices().exists(i => owes(later.links[i]))) later.failing("cutoff") else later
  }

  pure def setTopic(s: Carrier, topic: int): Carrier =
    if (s.topic == topic) s
    else {
      val later = { ...s, topic: topic }.cutOff(true)
      if (later.stage == "running" and later.progress > 0) later.order("topic", topic, 0) else later
    }

  pure def drop(s: Carrier, key: int): Carrier =
    if (not(s.isActive(key))) s
    else {
      val index = s.activeAt(key)
      val link = s.links[index]
      val later = { ...s, links: s.links.replaceAt(index, { ...link, grant: 0, spent: 0, dropped: 0 }) }
      val ordered = later.revoked(link)
      ordered.order("drop", link.number, 0).tell("disconnected", key)
    }

  pure def revokeOne(s: Carrier, key: int): Carrier =
    if (not(s.isActive(key))) s
    else {
      val index = s.activeAt(key)
      val link = s.links[index]
      val later = { ...s, links: s.links.replaceAt(index, { ...link, grant: 0, spent: 0 }) }
      val ordered = later.revoked(link)
      if (owes(link)) ordered.drop(key) else ordered
    }

  pure def send(s: Carrier, key: int, secret: bool): Carrier =
    if (not(s.isActive(key))) s
    else {
      val index = s.activeAt(key)
      val link = s.links[index]
      if ((secret and s.topic == 0) or link.pending.length() >= MOST_PENDING) s.drop(key)
      else {
        val fresh = secret and link.grant == 0
        val grants = if (fresh) s.grants + 1 else s.grants
        val grant = if (fresh) grants else link.grant
        val sent = { ...link, grant: grant, pending: link.pending.append({ age: 0, secret: secret }) }
        val later = { ...s, grants: grants, links: s.links.replaceAt(index, sent) }
        val granted = if (fresh) later.order("grant", 0, grant) else later
        granted.order("send", link.number, if (secret) grant else 0)
      }
    }

  pure def launch(s: Carrier, fresh: bool): Carrier =
    { ...s, stage: "running", left: STARTUP, progress: 0, listened: 0 }
      .order(if (fresh) "start" else "restart", 0, 0)

  pure def tryAgain(s: Carrier): Carrier = { ...s, failures: 0 }.launch(false)

  pure def leaveWhenTold(s: Carrier): Carrier =
    if (s.stage != "farewell") s
    else if (s.links.indices().forall(i => s.links[i].pending.length() == 0))
      { ...s, stage: "leaving", left: STOP }.disconnectAll().order("stop", 0, 0)
    else if (s.left == 0) { ...s, stage: "dying" }.disconnectAll().order("kill", 0, 0)
    else s

  pure def stop(s: Carrier): Carrier = {
    val quiet = s.cutOff(false).setTopic(0)
    if (quiet.stage == "running") { ...quiet, stage: "farewell", left: FAREWELL }.leaveWhenTold()
    else if (quiet.stage == "failing") { ...quiet, stage: "dying" }
    else if (quiet.stage == "pausing" or quiet.stage == "gone") { ...quiet, stage: "off" }
    else quiet
  }

  pure def end(s: Carrier): Carrier = {
    val failed = { ...s.failing("broken"), does: [] }
    if (failed.stage != "failing") { ...failed, stage: "off" }
    else if (failed.why == "denied") { ...failed, stage: "gone" }
    else if (failed.why == "cutoff") failed.launch(false)
    else {
      val failures = if (failed.stable) 0 else failed.failures
      if (failed.why == "rebind") { ...failed, stage: "pausing", left: 1000, failures: failures }
      else if (failures < 3) { ...failed, stage: "pausing", left: pause(failures), failures: failures + 1 }
      else { ...failed, stage: "gone", failures: failures }
    }
  }

  pure def pass(s: Carrier, time: int): Carrier = {
    pure def cap(value: int, most: int): int = if (value > most) most else value
    {
      ...s,
      left: if (s.left > time) s.left - time else 0,
      listened: if (s.stage == "running" and s.progress == 3) cap(s.listened + time, STABLE) else s.listened,
      links: s.links.foldl([], (links, link) => links.append({
        ...link,
        dropped: if (link.dropped == NEVER) NEVER else cap(link.dropped + time, HANDOFF),
        pending: link.pending.foldl([], (frames, frame) =>
          frames.append({ ...frame, age: cap(frame.age + time, HANDOFF) })),
      })),
    }
  }

  pure def tick(s: Carrier): Carrier =
    if (s.stage == "running") {
      val slow = s.progress < 3 and s.left == 0
      if (slow or s.links.indices().exists(i => s.links[i].dropped >= HANDOFF)) s.failing("broken")
      else s.links.foldl(s, (now, link) =>
        if (link.dropped == NEVER and link.pending.length() > 0 and link.pending[0].age >= HANDOFF)
          now.drop(link.key) else now)
    }
    else if (s.stage == "pausing" and s.left == 0) s.launch(false)
    else if (s.stage == "farewell") s.leaveWhenTold()
    else if (s.stage == "leaving" and s.left == 0) { ...s, stage: "dying" }.order("kill", 0, 0)
    else s

  pure def quiet(s: Carrier): Carrier = { ...s, does: [], heard: [] }

  pure def helperRuns(s: Carrier): bool =
    Set("running", "farewell", "leaving").contains(s.stage)

  action becomes(later: Carrier, name: str): bool = all {
    c' = later, what' = name,
  }

  action init = all {
    c' = {
      stage: "off", left: 0, progress: 0, listened: 0, why: "", stable: false, topic: 0, links: [],
      known: false, numbers: 0, grants: 0, failures: 0, does: [], heard: [],
    },
    what' = "init",
  }

  action isStarted = all {
    Set("off", "gone").contains(c.stage),
    becomes(
      if (c.stage == "gone") c.quiet().tryAgain() else { ...c.quiet(), known: false, failures: 0 }.launch(true),
      "start"),
  }

  action isStopped = becomes(c.quiet().stop(), "stop")

  action topicChanges = {
    nondet topic = TOPICS.oneOf()
    all { c.stage != "off", becomes(c.quiet().setTopic(topic), "topic") }
  }

  action scopeChanges = {
    nondet same_room = Set(true, false).oneOf()
    becomes(c.quiet().cutOff(same_room), if (same_room) "roster" else "scope")
  }

  action oneIsRevoked = {
    nondet key = KEYS.oneOf()
    becomes(c.quiet().revokeOne(key), "revoke")
  }

  action frameIsSent = {
    nondet key = KEYS.oneOf()
    nondet secret = Set(true, false).oneOf()
    all { c.grants < MOST_GRANTS, becomes(c.quiet().send(key, secret), "send") }
  }

  action helperGoesOn = all {
    c.stage == "running", c.progress < 3,
    val s = c.quiet()
    val later = { ...s, progress: s.progress + 1, listened: 0 }
    becomes(
      if (s.progress == 0) { ...later, known: true }.order("topic", s.topic, 0).tell("identified", 0) else later,
      "progress"),
  }

  action helperConnects = {
    nondet key = KEYS.oneOf()
    all {
      c.stage == "running", c.progress == 3, c.links.length() < 2, c.numbers < MOST_LINKS,
      c.links.indices().forall(i => c.links[i].key != key),
      val s = c.quiet()
      val link = { key: key, number: s.numbers + 1, pending: [], grant: 0, spent: 0, dropped: NEVER }
      becomes({ ...s, numbers: s.numbers + 1, links: s.links.append(link) }.tell("connected", key), "connected"),
    }
  }

  action helperSends = {
    nondet index = c.links.indices().oneOf()
    val link = c.links[index]
    val told = { ...c.quiet(), links: c.links.replaceAt(index, { ...link, pending: link.pending.tail() }) }
    all {
      Set("running", "farewell").contains(c.stage), link.pending.length() > 0,
      becomes(told.leaveWhenTold(), "sent"),
    }
  }

  action frameArrives = {
    nondet index = c.links.indices().oneOf()
    val link = c.links[index]
    val later = { ...c.quiet(), links: c.links.replaceAt(index, { ...link, spent: 0 }) }
    val ordered = later.revoked({ ...link, grant: 0 })
    all {
      c.stage == "running",
      becomes(if (link.dropped == NEVER and c.topic > 0) ordered.tell("frame", link.key) else ordered, "frame"),
    }
  }

  action helperDisconnects = {
    nondet index = c.links.indices().oneOf()
    val link = c.links[index]
    val left = c.links.slice(0, index).concat(c.links.slice(index + 1, c.links.length()))
    val later = { ...c.quiet(), links: left }
    val ordered = later.revoked(link)
    all {
      c.stage == "running",
      becomes(if (link.dropped == NEVER) ordered.tell("disconnected", link.key) else ordered, "disconnected"),
    }
  }

  action helperComplains = {
    nondet why = Set("denied", "broken").oneOf()
    all { c.stage == "running", becomes(c.quiet().failing(why), "complains") }
  }

  action helperEnds = all {
    Set("failing", "leaving", "dying").contains(c.stage),
    becomes(c.quiet().end(), "ended"),
  }

  action helperCrashes = all {
    Set("running", "farewell").contains(c.stage),
    becomes(c.quiet().end(), "ended"),
  }

  action networkChanges = becomes(
    if (c.stage == "running") c.quiet().failing("rebind")
    else if (c.stage == "failing" and c.why != "cutoff") { ...c.quiet(), why: "rebind" }
    else if (c.stage == "gone") c.quiet().tryAgain()
    else c.quiet(),
    "network")

  action timePasses = {
    nondet time = TIMES.oneOf()
    becomes(c.quiet().pass(time).tick(), "time")
  }

  action step = any {
    isStarted, isStarted, isStarted, helperGoesOn, helperGoesOn, helperGoesOn, helperGoesOn,
    helperConnects, helperConnects, helperConnects, frameIsSent, frameIsSent, frameIsSent, frameIsSent,
    helperSends, helperSends, frameArrives, topicChanges, topicChanges, scopeChanges, oneIsRevoked, timePasses,
    helperDisconnects, helperEnds, helperEnds, helperEnds, helperCrashes, helperComplains, networkChanges, isStopped,
  }

  action calmStep = any {
    isStarted, isStarted, isStarted, isStarted, helperGoesOn, helperGoesOn, helperGoesOn, helperGoesOn,
    helperConnects, helperConnects, helperConnects, helperConnects, topicChanges, frameIsSent, frameIsSent,
    frameArrives, helperSends, helperSends, oneIsRevoked, oneIsRevoked, scopeChanges, helperEnds, helperEnds, isStopped,
  }

  action failingStep = any {
    isStarted, isStarted, isStarted, helperGoesOn, helperCrashes, helperEnds, helperEnds, timePasses, timePasses, networkChanges,
  }

  pure def grantOf(s: Carrier): Set[int] =
    s.links.indices().map(i => s.links[i].grant).union(s.links.indices().map(i => s.links[i].spent)).exclude(Set(0))

  val nothingSecretOutlivesItsPermission =
    (Set("scope", "roster", "topic", "stop").contains(what) and c.does.length() > 0)
      implies c.links.indices().forall(i => not(owes(c.links[i])))
  val anotherRoomKeepsNoPermission = what == "scope" implies grantOf(c) == Set()
  val aRevokedLinkOwesNothing = what == "revoke" implies c.links.indices().forall(i =>
    c.links[i].dropped != NEVER or c.links[i].grant != 0 or not(owes(c.links[i])))
  val secretsNeedARoom = c.topic == 0 implies c.links.indices().forall(i => c.links[i].grant == 0)
  val onlySecretsAreGranted = c.does.indices().forall(i =>
    (c.does[i].op == "send" and c.does[i].grant != 0) implies
      c.links.indices().exists(j => c.links[j].grant == c.does[i].grant))
  val aDroppedLinkHasNoGrant = c.links.indices().forall(i => c.links[i].dropped != NEVER implies c.links[i].grant + c.links[i].spent == 0)
  val linksNeedAHelper = c.links.length() > 0 implies Set("running", "farewell").contains(c.stage)
  val triesAreCounted = c.failures <= 3
  val orAnEndIsNear = Set("farewell", "leaving", "pausing").contains(c.stage) implies c.left <= 4000
  val everyLinkIsToldOnce = c.heard.indices().forall(i => c.heard.indices().forall(j =>
    (i != j and c.heard[i].op == "disconnected") implies c.heard[i] != c.heard[j]))

  invariant safe = and {
    nothingSecretOutlivesItsPermission, anotherRoomKeepsNoPermission, aRevokedLinkOwesNothing, secretsNeedARoom, onlySecretsAreGranted,
    aDroppedLinkHasNoGrant, linksNeedAHelper, triesAreCounted, orAnEndIsNear, everyLinkIsToldOnce,
  }

  observation cutOffWhileOwing = what == "roster" and c.stage == "failing"
  observation oneIsDroppedAndOneStays = what == "revoke" and c.links.length() == 2 and c.links.indices().exists(i => c.links[i].dropped == 0)
  observation givesUp = c.stage == "gone" and c.why == "broken"
  observation aSpentPermissionStays = c.links.indices().exists(i => c.links[i].spent != 0 and c.links[i].grant != 0)
  observation triesAgainAfterGivingUp = what == "start" and c.why == "broken" and c.does.indices().exists(i => c.does[i].op == "restart")
  observation theNetworkChangesWhileFailing = what == "network" and c.why == "rebind" and c.stage == "failing" and c.does.length() == 0
  observation farewellTakesTime = c.stage == "farewell"
  observation startsAgainAtOnce = what == "ended" and c.stage == "running"
}

module real {
  import carrier(
    KEYS = Set(1, 2), TOPICS = Set(0, 1, 2), TIMES = Set(100, 500, 1000, 2000, 4000, 15000, 22000),
    MOST_LINKS = 1000, MOST_GRANTS = 1000, MOST_PENDING = 16).*
}

module small {
  import carrier(
    KEYS = Set(1, 2), TOPICS = Set(0, 1), TIMES = Set(22000),
    MOST_LINKS = 2, MOST_GRANTS = 1, MOST_PENDING = 2).*
}
