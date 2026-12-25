module session {
  type World = {
    refresh: int,
    client: int,
    storing: int,
    oldRefresh: int,
    oldClient: int,
    signIns: int,
    access: int,
    fresh: bool,
    signedOut: bool,
    generation: int,
    renewing: int,
    unstored: int,
    insteadOf: int,
    live: int,
    closing: bool,
    waiting: bool,
    told: str,
    handed: int,
    reported: int,
    revoked: int,
  }

  var c: World

  var out: bool

  var lost: bool

  pure def accountOf(token: int): int = token / 10

  pure def newest(w: World): int = w.signIns * 10

  pure def mayRenew(w: World, token: int): bool = token != 0 and token == w.live and token % 10 < 3

  pure def quiet(w: World): World = { ...w, told: "nothing", handed: 0, revoked: 0 }

  pure def answer(w: World, told: str): World =
    { ...w, renewing: 0, waiting: false, told: if (w.waiting) told else "nothing" }

  pure def handOut(w: World): World =
    { ...w.answer("token"), handed: if (w.waiting) w.access else 0 }

  pure def hold(w: World, token: int): World =
    { ...w, access: token, fresh: true, generation: w.generation + 1 }.handOut()

  pure def forget(w: World): World =
    { ...w, access: 0, fresh: false, signedOut: true, generation: w.generation + 1, unstored: 0 }

  pure def stopped(w: World): World = {
    ...w.quiet(), storing: 0, access: 0, fresh: false, signedOut: false, generation: 0, renewing: 0, unstored: 0,
    closing: false, waiting: false, reported: 0,
  }

  pure def keepAgain(w: World, kept: bool): World =
    if (w.unstored == 0) w
    else if (w.refresh != w.insteadOf) { ...w, unstored: 0 }
    else if (kept) { ...w, refresh: w.unstored, unstored: 0 }
    else w

  pure def useOrRenew(w: World): World =
    if (w.access != 0 and w.fresh) w.handOut()
    else { ...w, renewing: if (w.unstored != 0) w.unstored else w.refresh }

  action becomes(after: World): bool = all {
    c' = after,
    out' = out,
    lost' = lost,
  }

  action renewalLeadsTo(after: World): bool =
    if (c.closing) all {
      c' = after.stopped(),
      out' = out,
      lost' = (lost or after.unstored != 0),
    } else becomes(after)

  action init = all {
    c' = {
      refresh: 0, client: 0, storing: 0, oldRefresh: 0, oldClient: 0, signIns: 0, access: 0, fresh: false,
      signedOut: false, generation: 0, renewing: 0, unstored: 0, insteadOf: 0, live: 0, closing: false,
      waiting: false, told: "nothing", handed: 0, reported: 0, revoked: 0,
    },
    out' = false,
    lost' = false,
  }

  action userSignsIn = all {
    c.storing == 0, not(c.closing), c.signIns < 4,
    becomes({
      ...c.quiet(), storing: 1, signIns: c.signIns + 1, oldRefresh: c.refresh, oldClient: c.client, refresh: 0,
    }),
  }

  action partIsStored = all {
    Set(1, 2).contains(c.storing),
    becomes({ ...c.quiet(), storing: c.storing + 1, client: c.signIns }),
  }

  action signInIsStored = all {
    c.storing == 3,
    c' = {
      ...c.quiet(), storing: 0, refresh: c.newest(), live: c.newest(), signedOut: false, unstored: 0,
    }.hold(c.newest()),
    out' = false,
    lost' = false,
  }

  action partCannotBeStored = all {
    c.storing != 0,
    becomes({ ...c.quiet(), storing: 0, refresh: c.oldRefresh, client: c.oldClient }),
  }

  action userSignsOut = {
    nondet deleted = Set(true, true, false).oneOf()
    val revoked = if (c.unstored != 0) c.unstored else c.refresh
    all {
      c.storing == 0, not(c.closing),
      c' = {
        ...c.quiet().forget(), refresh: if (deleted) 0 else c.refresh, revoked: revoked,
        live: if (revoked == c.live) 0 else c.live,
      }.answer("sign in"),
      out' = (deleted or c.refresh == 0),
      lost' = lost,
    }
  }

  action translatorAsks = {
    nondet readable = Set(true, true, false).oneOf()
    nondet kept = Set(true, false).oneOf()
    val asking = { ...c.quiet(), waiting: true }
    all {
      c.storing == 0, not(c.closing),
      becomes(
        if (c.signedOut) asking.answer("sign in")
        else if (c.renewing != 0) asking
        else if (c.access != 0 and c.fresh and (c.unstored == 0 or not(readable))) asking.handOut()
        else if (not(readable)) asking.answer("not now")
        else if (c.refresh == 0) { ...asking, unstored: 0 }.answer("sign in")
        else asking.keepAgain(kept).useOrRenew()),
    }
  }

  action serverRenews = all {
    c.storing == 0, c.renewing != 0, c.renewing == c.live,
    renewalLeadsTo(c.quiet().hold(c.renewing)),
  }

  action serverRotates = {
    nondet kept = Set(true, false).oneOf()
    val token = c.renewing + 1
    val rotated = { ...c.quiet(), live: token }
    all {
      c.storing == 0, c.mayRenew(c.renewing),
      renewalLeadsTo(
        if (kept) { ...rotated, refresh: token, unstored: 0 }.hold(token)
        else if (c.unstored != 0) { ...rotated, unstored: token }.hold(token)
        else {
          ...rotated, unstored: token, insteadOf: c.renewing, reported: c.reported + 1,
        }.hold(token)),
    }
  }

  action serverEndsTheSession = {
    nondet readable = Set(true, true, false).oneOf()
    val ended = { ...c.quiet(), live: if (c.renewing == c.live) 0 else c.live, unstored: 0 }
    all {
      c.storing == 0, c.renewing != 0,
      renewalLeadsTo(
        if (not(readable)) ended.answer("not now")
        else if (c.refresh != 0 and c.refresh != c.renewing) { ...ended, renewing: c.refresh }
        else { ...ended.forget(), refresh: 0 }.answer("sign in")),
    }
  }

  action planIsMissing = all {
    c.storing == 0, c.renewing != 0,
    renewalLeadsTo(c.quiet().answer("sign in")),
  }

  action serverIsAway = all {
    c.storing == 0, c.renewing != 0,
    renewalLeadsTo(c.quiet().answer("not now")),
  }

  action otherProcessRenews = all {
    c.storing == 0, not(c.closing), c.mayRenew(c.refresh),
    becomes({ ...c.quiet(), refresh: c.refresh + 1, live: c.live + 1 }),
  }

  action tokenAges = all {
    c.fresh, c.storing == 0, not(c.closing),
    becomes({ ...c.quiet(), fresh: false }),
  }

  action serviceRefusesTheToken = {
    nondet current = Set(true, false).oneOf()
    all {
      c.storing == 0, not(c.closing), c.generation > 0,
      becomes(if (current) { ...c.quiet(), access: 0, fresh: false } else c.quiet()),
    }
  }

  action appCloses = all {
    c.storing == 0, not(c.closing),
    c' = if (c.renewing == 0) c.stopped() else { ...c.quiet(), closing: true },
    out' = out,
    lost' = (lost or (c.renewing == 0 and c.unstored != 0)),
  }

  action processDies = {
    nondet unheard = Set(true, false).oneOf()
    all {
      not(unheard) or c.mayRenew(c.renewing),
      c' = { ...c.stopped(), live: if (unheard) c.live + 1 else c.live },
      out' = out,
      lost' = (lost or unheard or c.unstored != 0 or c.storing != 0),
    }
  }

  action step = any {
    userSignsIn, partIsStored, partIsStored, partIsStored, signInIsStored, signInIsStored, partCannotBeStored, userSignsOut,
    translatorAsks, translatorAsks, translatorAsks, serverRenews, serverRotates, serverRotates, serverEndsTheSession,
    planIsMissing, serverIsAway, otherProcessRenews, tokenAges, serviceRefusesTheToken, appCloses, processDies,
  }

  val signedOutStaysOut = out implies c.refresh == 0 and c.access == 0
  val storedPartsBelongTogether = c.refresh != 0 implies accountOf(c.refresh) == c.client
  val tokensAreOfTheAccount = c.access != 0 and c.storing == 0 implies accountOf(c.access) == c.client
  val nobodyIsForgotten = c.waiting implies c.renewing != 0
  val nobodyIsLockedOut =
    c.live != 0 and c.storing == 0 and not(lost) implies c.refresh == c.live or c.unstored == c.live
  val safe = and {
    signedOutStaysOut, storedPartsBelongTogether, tokensAreOfTheAccount, nobodyIsForgotten, nobodyIsLockedOut,
  }

  val neverSignsOutWhileRenewing = not(out and c.told == "sign in")
  val neverSignsInOverARenewal = not(c.storing == 3 and c.renewing != 0)
  val neverDiesHalfStored = not(c.refresh == 0 and c.client != 0 and c.signIns > 1 and c.generation == 0 and c.storing == 0)
  val neverRenewsAnUnstoredToken = not(c.unstored != 0 and c.renewing == c.unstored)
  val neverTurnsToTheOtherToken = not(c.renewing != 0 and c.renewing == c.refresh and c.access != 0 and c.access + 1 < c.refresh)
  val neverClosesDuringARenewal = not(c.closing)
}
