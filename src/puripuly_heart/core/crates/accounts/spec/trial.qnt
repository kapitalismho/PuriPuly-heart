module trial {
  type Slot = {
    binding: int,
    ackToken: int,
    key: int,
    claimed: bool,
  }

  type World = {
    source: str,
    other: Slot,
    owner: str,
    op: int,
    token: int,
    binding: int,
    ackToken: int,
    key: int,
    acking: int,
    active: int,
    claimed: bool,
    goal: str,
    doing: str,
    write: str,
    later: str,
    result: str,
    asked: str,
    authorized: bool,
    reissued: bool,
    toAck: bool,
    inVain: bool,
    questions: int,
    failures: int,
    failedResumes: int,
    got: int,
  }

  type Broker = {
    held: str,
    offered: int,
    travels: bool,
    whose: str,
    oldRequests: Set[str],
    oldKeys: Set[str],
  }

  var c: World
  var b: Broker

  var ops: int
  var made: int
  var confirmed: Set[int]
  var sent: int
  var givenUp: bool
  var died: bool
  var wentWrong: bool
  var forgot: Set[str]

  pure def usable(w: World): bool =
    and { w.key > 0, w.op == 0 or w.owner != w.source, w.binding == w.key, w.active == w.key }

  pure def ended(w: World, result: str): World = { ...w, doing: "ended", result: result }

  pure def writes(w: World, first: str, later: str): World =
    { ...w, doing: "writing", write: first, later: later }

  pure def limit(w: World): int = if (w.goal == "sign in") 60 else 1

  pure def ask(w: World): World = { ...w, doing: "asking", questions: w.questions + 1 }

  pure def askAgain(w: World): World =
    if (w.questions == 0) w.ask()
    else if (w.questions >= w.limit()) w.ended("recovering")
    else { ...w, doing: "pausing" }

  pure def resumeFails(w: World): World =
    if (w.failedResumes == 4) w.ended("recovering")
    else { ...w, failedResumes: w.failedResumes + 1 }.askAgain()

  pure def store(w: World, key: int): World =
    { ...w, got: key, inVain: false }.writes("binding", "acking")

  pure def settle(w: World): World = w.writes("settle", "ok")

  pure def drop(w: World, later: str): World = w.writes("drop", later)

  pure def checkKey(w: World): World =
    if (w.usable()) w.ended("ok") else w.ended("key required")

  pure def holds(w: World, key: int): bool =
    w.key == key and w.binding == key and w.ackToken == key

  pure def unrecorded(w: World): str =
    if (w.key > 0 and not(w.claimed)) "claim"
    else if (w.other.key > 0 and not(w.other.claimed)) "claim other"
    else "none"

  pure def hasOther(w: World): bool = w.other.claimed or w.other.key > 0

  pure def asksPerson(w: World): World = {
    val then_ = if (w.hasOther()) "claimed" else "authorizing"
    if (w.unrecorded() != "none") w.writes(w.unrecorded(), then_)
    else if (w.hasOther()) w.ended("claimed")
    else { ...w, doing: "authorizing" }
  }

  pure def looks(w: World): World =
    if (w.op > 0 and w.owner != w.source) w.ended("other pending")
    else if (w.acking > 0) {
      if (w.holds(w.acking)) { ...w, doing: "acking", got: w.acking }
      else if (w.op > 0) { ...w, inVain: true }.askAgain()
      else w.ended("delivery lost")
    }
    else if (w.op > 0) w.askAgain()
    else if (w.goal == "sign in") w.asksPerson()
    else w.checkKey()

  pure def begins(w: World, goal: str): World = {
    val started = {
      ...w, goal: goal, asked: "nothing", authorized: false, reissued: false, toAck: false,
      inVain: false, questions: 0, failures: 0, failedResumes: 0, got: 0, result: "none",
    }
    if (goal == "sign in" or w.source == "qq") started.looks()
    else if (w.unrecorded() != "none") started.writes(w.unrecorded(), if (w.hasOther()) "claimed" else "looking")
    else if (w.hasOther()) started.ended("claimed")
    else started.looks()
  }

  pure def goesOn(w: World): World =
    if (Set("issuing", "acking", "authorizing").contains(w.later)) { ...w, doing: w.later }
    else if (w.later == "looking") w.looks()
    else if (w.later == "claims") w.asksPerson()
    else if (w.later == "check key") w.checkKey()
    else w.ended(w.later)

  pure def mayReissue(w: World): bool = w.source == "discord" and w.authorized and not(w.reissued)

  pure def unknown(w: World): World =
    if (w.asked == "busy") w.askAgain()
    else if (w.asked == "lost" and w.mayReissue()) { ...w, reissued: true, doing: "issuing" }
    else if (w.asked == "lost" and w.reissued) w.askAgain()
    else if (w.asked != "nothing") w.drop("request")
    else w.drop(if (w.goal == "sign in") "claims" else "check key")

  pure def stands(w: World, held: str, offered: int): World =
    if (held == "unknown") { ...w, failures: 0 }.unknown()
    else {
      val refused = w.asked == "refused"
      val seen = { ...w, failures: 0, asked: if (Set("refused", "failed").contains(w.asked)) "lost" else w.asked }
      if (held == "stopped") seen.drop(if (refused) "request" else "stopped")
      else if (held == "failed" or held == "late") seen.drop(if (refused) "request" else "expired")
      else if (held == "creating") seen.askAgain()
      else if (held == "ready" or held == "fresh") { ...seen, doing: "resuming", toAck: false }
      else if (held == "active") {
        if (w.key == offered and w.binding == offered) { ...seen, got: offered }.settle() else seen.ended("unbound")
      }
      else if (w.holds(offered) and not(w.inVain)) { ...seen, doing: "acking", got: offered }
      else { ...seen, doing: "resuming", toAck: true }
    }

  pure def written(w: World): World =
    if (w.write == "token") { ...w, token: w.got }
    else if (w.write == "begin") { ...w, op: w.got, owner: w.source }
    else if (w.write == "binding") { ...w, binding: w.got }
    else if (w.write == "ack token") { ...w, ackToken: w.got }
    else if (w.write == "key") { ...w, key: w.got }
    else if (w.write == "deliver") { ...w, acking: w.got, active: w.got }
    else if (w.write == "settle") { ...w, op: 0, owner: "none", acking: 0, active: w.got, claimed: true }
    else if (w.write == "claim") { ...w, claimed: true }
    else if (w.write == "claim other") { ...w, other: { ...w.other, claimed: true } }
    else if (w.write == "drop") {
      val own = w.binding > 0 and w.active == w.binding and w.acking > 0
      { ...w, op: 0, owner: "none", acking: 0, active: if (own) 0 else w.active }
    }
    else if (w.write == "forget ack token") { ...w, ackToken: 0 }
    else { ...w, token: 0 }

  pure def following(w: World): World =
    if (w.write == "token") { ...w, write: "begin" }
    else if (w.write == "binding") { ...w, write: "ack token" }
    else if (w.write == "ack token") { ...w, write: "key" }
    else if (w.write == "key") { ...w, write: "deliver" }
    else if (w.write == "settle" or w.write == "drop") { ...w, write: "forget ack token" }
    else if (w.write == "forget ack token") { ...w, write: "forget token" }
    else w.goesOn()

  pure def notWritten(w: World): World =
    if (Set("forget ack token", "forget token").contains(w.write)) w.following()
    else if (w.write == "drop") w.ended(if (Set("claims", "check key").contains(w.later)) "not stored" else w.later)
    else if (w.write == "begin") w.writes("forget token", "not stored")
    else if (w.write == "settle") w.ended("acknowledge later")
    else w.ended("not stored")

  action init = {
    nondet account = Set("discord", "qq").oneOf()
    all {
      c' = {
        source: account, other: { binding: 0, ackToken: 0, key: 0, claimed: false }, owner: "none", op: 0, token: 0, binding: 0, ackToken: 0, key: 0, acking: 0, active: 0, claimed: false,
        goal: "none", doing: "off", write: "none", later: "none", result: "none", asked: "nothing",
        authorized: false, reissued: false, toAck: false, inVain: false, questions: 0, failures: 0, failedResumes: 0, got: 0,
      },
      b' = { held: "unknown", offered: 0, travels: false, whose: account, oldRequests: Set(), oldKeys: Set() },
      ops' = 0, made' = 0, confirmed' = Set(), sent' = 0, givenUp' = false, died' = false, wentWrong' = false, forgot' = Set(),
    }
  }

  pure def isOpen(broker: Broker): bool = Set("creating", "offered", "expired", "active").contains(broker.held)

  pure def hasKey(broker: Broker): bool = broker.isOpen() or broker.held == "late"

  pure def mayOffer(broker: Broker): bool = not(broker.oldKeys.contains(broker.whose))

  pure def isForgotten(broker: Broker): Broker = {
    ...broker, held: "unknown", offered: 0, travels: false,
    oldRequests: if (broker.travels) broker.oldRequests.union(Set(broker.whose)) else broker.oldRequests,
    oldKeys: if (broker.hasKey()) broker.oldKeys.union(Set(broker.whose)) else broker.oldKeys,
  }

  action becomes(after: World, broker: Broker): bool = all {
    c' = after,
    b' = broker,
    sent' = if (after.doing == "issuing" and c.doing != "issuing") sent + 1 else if (c.doing == "off") 0 else sent,
    givenUp' = or {
      givenUp,
      and { Set("asking", "resuming").contains(c.doing), after.doing == "writing", after.write == "drop", broker.isOpen() },
    },
    ops' = ops, confirmed' = confirmed, died' = died, wentWrong' = wentWrong, forgot' = forgot,
  }

  action userSwitches = all {
    c.doing == "off",
    becomes({
      ...c, source: if (c.source == "discord") "qq" else "discord",
      binding: c.other.binding, ackToken: c.other.ackToken, key: c.other.key, claimed: c.other.claimed,
      other: { binding: c.binding, ackToken: c.ackToken, key: c.key, claimed: c.claimed },
    }, b),
    made' = made,
  }

  action userSignsIn = all {
    c.doing == "off", not(c.usable()),
    becomes(c.begins("sign in"), b), made' = made,
  }

  action appPrepares = all {
    c.doing == "off",
    becomes(c.begins("prepare"), b), made' = made,
  }

  action resultIsSeen = all {
    c.doing == "ended",
    becomes({ ...c, doing: "off", result: "none" }, b), made' = made,
  }

  action personConfirms = all {
    c.doing == "authorizing", ops < 5,
    c' = { ...c, authorized: true, got: ops + 1 }.writes("token", "issuing"),
    b' = { ...b, held: "unknown", offered: 0, travels: false, whose: c.source },
    ops' = ops + 1,
    sent' = sent, made' = made, confirmed' = confirmed, givenUp' = givenUp, died' = died, wentWrong' = wentWrong,
    forgot' = forgot,
  }

  action personGivesUp = all {
    c.doing == "authorizing",
    becomes(c.ended("authorization"), b), made' = made,
  }

  action userCancels = all {
    Set("authorizing", "issuing", "asking", "resuming", "acking", "pausing").contains(c.doing),
    becomes(c.ended("cancelled"), b), made' = made,
  }

  action writeSucceeds = {
    val after = c.written().following()
    all {
      c.doing == "writing",
      c' = after,
      b' = if (c.write == "drop") b.isForgotten() else b,
      forgot' = if (c.write == "drop") forgot.union(Set(c.source)) else forgot,
      givenUp' = givenUp,
      sent' = if (after.doing == "issuing") sent + 1 else sent,
      ops' = ops, made' = made, confirmed' = confirmed, died' = died, wentWrong' = wentWrong,
    }
  }

  action writeFails = all {
    c.doing == "writing",
    c' = c.notWritten(),
    b' = b,
    sent' = sent, ops' = ops, made' = made, confirmed' = confirmed, givenUp' = givenUp, died' = died, wentWrong' = true,
    forgot' = forgot,
  }

  pure def issued(w: World, how: str): World =
    if (Set("refused", "unsent").contains(how) and not(w.reissued)) w.drop("request")
    else if (Set("failed", "unsent").contains(how) and w.reissued) { ...w, asked: "lost" }.askAgain()
    else { ...w, asked: how }.askAgain()

  pure def offers(broker: Broker, number: int): Broker = { ...broker, held: "offered", offered: number }

  action keyIsIssued = {
    nondet answered = Set(true, false).oneOf()
    all {
      c.doing == "issuing", b.held == "unknown", b.mayOffer(), made < 9,
      becomes(if (answered) c.store(made + 1) else c.issued("lost"), b.offers(made + 1)),
      made' = made + 1,
    }
  }

  action issueIsSlow = {
    nondet arrives = Set(true, false).oneOf()
    all {
      c.doing == "issuing", b.held == "unknown", arrives implies b.mayOffer(),
      becomes(c.issued("lost"), if (arrives) { ...b, held: "creating" } else { ...b, travels: true }),
      made' = made,
    }
  }

  action issueIsTaken = {
    nondet how = Set("lost", "failed").oneOf()
    nondet held = Set("creating", "fresh").oneOf()
    all {
      c.doing == "issuing", b.held == "unknown", held == "creating" implies b.mayOffer(),
      becomes(c.issued(how), { ...b, held: held }),
      made' = made,
    }
  }

  action issueIsRefused = {
    nondet known = Set(true, false).oneOf()
    all {
      c.doing == "issuing",
      becomes(
        if (b.travels) c.issued("busy")
        else if (known) c.issued("refused")
        else c.issued("failed"), b),
      made' = made,
    }
  }

  action issueIsNotSent = all {
    c.doing == "issuing",
    becomes(c.issued("unsent"), b), made' = made,
  }

  action oldRequestArrives = {
    nondet whose = b.oldRequests.oneOf()
    nondet accepted = Set(true, false).oneOf()
    val refused = b.oldKeys.contains(whose) or b.whose == whose and b.hasKey()
    all {
      becomes(c, {
        ...b, oldRequests: b.oldRequests.exclude(Set(whose)),
        oldKeys: if (accepted and not(refused)) b.oldKeys.union(Set(whose)) else b.oldKeys,
      }),
      made' = made,
    }
  }

  action oldKeyLapses = {
    nondet whose = b.oldKeys.oneOf()
    all {
      becomes(c, { ...b, oldKeys: b.oldKeys.exclude(Set(whose)) }), made' = made,
    }
  }

  action lateRequestArrives = {
    nondet accepted = Set(true, false).oneOf()
    all {
      b.travels, made < 9, accepted implies b.held == "unknown" and b.mayOffer(),
      val broker = { ...b, travels: false }
      becomes(c, if (accepted) broker.offers(made + 1) else broker),
      made' = if (accepted) made + 1 else made,
    }
  }

  action brokerFinishes = {
    nondet how = Set("offered", "ready", "failed", "stopped").oneOf()
    all {
      b.held == "creating", made < 9, how == "offered" implies b.mayOffer(),
      becomes(c, if (how == "offered") b.offers(made + 1) else { ...b, held: how }),
      made' = if (how == "offered") made + 1 else made,
    }
  }

  action offerExpires = all {
    b.held == "offered" or b.held == "late",
    becomes(c, { ...b, held: if (b.held == "late") "failed" else "expired" }), made' = made,
  }

  action brokerBegins = all {
    b.held == "expired" or (c.doing == "resuming" and Set("fresh", "ready").contains(b.held)),
    becomes(c, { ...b, held: "creating" }), made' = made,
  }

  action hourPasses = all {
    Set("fresh", "ready", "offered", "expired").contains(b.held),
    becomes(c, { ...b, held: if (b.held == "offered") "late" else "failed" }), made' = made,
  }

  action statusIsTold = all {
    c.doing == "asking",
    becomes(c.stands(b.held, b.offered), b), made' = made,
  }

  action statusIsLost = all {
    c.doing == "asking",
    becomes(
      if (c.asked == "failed") c.ended("request")
      else if (c.failures == 4) c.ended("recovering")
      else { ...c, failures: c.failures + 1 }.askAgain(), b),
    made' = made,
  }

  action pauseEnds = all {
    c.doing == "pausing",
    becomes(c.ask(), b), made' = made,
  }

  action resumeIssues = {
    nondet answered = Set(true, false).oneOf()
    all {
      c.doing == "resuming", b.mayOffer(), made < 9,
      b.held == "ready" or b.held == "expired" or (b.held == "fresh" and c.source == "qq"),
      becomes(if (answered) c.store(made + 1) else c.resumeFails(), b.offers(made + 1)),
      made' = made + 1,
    }
  }

  action resumeIsRefused = all {
    c.doing == "resuming", Set("fresh", "ready", "expired").contains(b.held),
    becomes(if (c.toAck) c.resumeFails() else c.drop("resume"), { ...b, held: "ready" }), made' = made,
  }

  action resumeIsPutOff = all {
    c.doing == "resuming", c.source == "discord",
    becomes(c.ended("recovering"), b), made' = made,
  }

  action resumeIsLost = all {
    c.doing == "resuming",
    becomes(c.resumeFails(), b), made' = made,
  }

  action resumeWaits = all {
    c.doing == "resuming",
    becomes(
      if (b.held == "stopped") c.drop("stopped")
      else if (b.held == "failed" or b.held == "late") c.drop("expired")
      else if (c.toAck or not(Set("ready", "fresh").contains(b.held))) c.askAgain()
      else if (b.held == "ready" and c.mayReissue()) { ...c, reissued: true, doing: "issuing" }
      else c.drop("stalled"), b),
    made' = made,
  }

  action acknowledgementArrives = {
    nondet answered = Set(true, false).oneOf()
    val good = b.offered == c.got and Set("offered", "late", "active").contains(b.held)
    val after =
      if (not(answered)) c.ended("acknowledge later")
      else if (good) c.settle()
      else if (c.op == 0) c.ended("delivery lost")
      else if (c.questions == 0 and not(c.authorized)) { ...c, inVain: true }.askAgain()
      else { ...c, inVain: true, toAck: true, doing: "resuming" }
    all {
      c.doing == "acking",
      c' = after,
      b' = if (good) { ...b, held: "active" } else b,
      confirmed' = if (good) confirmed.union(Set(c.got)) else confirmed,
      sent' = sent, ops' = ops, made' = made, givenUp' = givenUp, died' = died, wentWrong' = wentWrong,
      forgot' = forgot,
    }
  }

  action acknowledgementIsLost = all {
    c.doing == "acking",
    becomes(c.ended("acknowledge later"), b), made' = made,
  }

  action processDies = {
    nondet halfway = Set(true, false).oneOf()
    all {
      c.doing != "off",
      c' = { ...(if (c.doing == "writing" and halfway) c.written() else c), doing: "off", result: "none" },
      b' =
        if (c.doing == "issuing" and halfway and b.held == "unknown") { ...b, travels: true }
        else if (c.doing == "writing" and halfway and c.write == "drop") b.isForgotten()
        else b,
      forgot' = if (c.doing == "writing" and halfway and c.write == "drop") forgot.union(Set(c.source)) else forgot,
      sent' = 0, ops' = ops, made' = made, confirmed' = confirmed, givenUp' = givenUp, died' = true, wentWrong' = wentWrong,
    }
  }

  action step = any {
    userSwitches, userSignsIn, userSignsIn, appPrepares, resultIsSeen, personConfirms, personConfirms, personConfirms, personGivesUp, userCancels,
    writeSucceeds, writeSucceeds, writeSucceeds, writeSucceeds, writeSucceeds, writeSucceeds, writeFails,
    keyIsIssued, issueIsSlow, issueIsTaken, issueIsRefused, issueIsNotSent, lateRequestArrives, brokerFinishes, offerExpires,
    brokerBegins, hourPasses, resumeIsRefused, resumeIsPutOff, resumeIsLost,
    oldRequestArrives, oldKeyLapses, statusIsTold, statusIsTold, statusIsTold, statusIsLost, pauseEnds, pauseEnds, resumeIssues, resumeIssues, resumeWaits,
    acknowledgementArrives, acknowledgementArrives, acknowledgementIsLost, processDies,
  }

  action secondIssueStep = any {
    userSignsIn, personConfirms, writeSucceeds, keyIsIssued, issueIsSlow, issueIsSlow, issueIsRefused, lateRequestArrives,
    brokerFinishes, offerExpires, brokerBegins, statusIsTold, pauseEnds, resumeIssues, resumeWaits, acknowledgementArrives, resultIsSeen,
  }

  val usedIsAcknowledged = c.usable() implies confirmed.contains(c.key)
  val storedBeforeAcknowledged = c.doing == "acking" implies c.holds(c.got)
  val oneSecondIssue = sent <= (if (c.source == "discord") 2 else 1)
  val noKeyIsGivenUp = not(givenUp)
  val issuedCanBeResumed = c.doing == "issuing" implies c.op > 0 and c.token == c.op
  val okMeansUsable = c.doing == "ended" and c.result == "ok" implies c.usable()
  val oneAccount = not(c.key > 0 and c.other.key > 0)
  val unknownIsForgotten = c.doing == "authorizing" or c.result == "key required" implies c.op == 0
  val recoveringKeepsTheOperation = c.result == "recovering" implies c.op > 0 and c.token == c.op
  val shutOutForAReason = and {
    c.result == "other pending" implies c.op > 0 and c.owner != c.source,
    c.result == "claimed" implies c.hasOther(),
  }
  val safe = and {
    usedIsAcknowledged, storedBeforeAcknowledged, oneSecondIssue, noKeyIsGivenUp, issuedCanBeResumed, okMeansUsable,
    oneAccount, unknownIsForgotten, recoveringKeepsTheOperation, shutOutForAReason,
  }

  val recoveredAfterDeath = died and c.usable()
  val secondIssueGivesKey = c.reissued and c.usable()
  val lateAnswerIsUsed = c.asked == "busy" and c.usable()
  val otherAccountAfterForgetting = c.usable() and forgot.exists(whose => whose != c.source)
  val newOfferAfterVoid = c.usable() and c.key > 1 and ops == 1
  val keyAfterFailedWrite = wentWrong and c.usable()
  val preparedAfterDeath = died and c.goal == "prepare" and c.usable() and c.result == "ok"
}
