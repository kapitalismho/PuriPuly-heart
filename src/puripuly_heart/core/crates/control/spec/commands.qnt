module commands {
  type Op = {
    by: int,
    kind: str,
    base: int,
    stage: str,
    stop: str,
    asked: bool,
    proven: bool,
    rekeyed: bool,
    saved: int,
    degraded: bool,
    verdict: str,
  }

  type Core = {
    ops: List[Op],
    queue: List[int],
    passing: List[int],
    hushes: List[int],
    frozen: bool,
    revision: int,
    changes: List[int],
    writer: int,
    writers: List[int],
  }

  type Disk = {
    prepared: Set[int],
    file: Set[int],
    saved: Set[int],
  }

  var c: Core
  var disk: Disk
  var keeps: int
  var looked: int -> int
  var written: Set[int]
  var asItWas: Set[int]
  var newKeys: Set[int]
  var key: int
  var proof: int
  var keyBefore: int
  var lost: bool
  var translating: bool
  var listening: bool

  pure val MOST = 6
  pure val NOBODY = 0
  pure val BOTH = Set(1, 2)
  pure val KINDS = Set("edit", "key", "bare", "line", "on", "off", "locale", "listen", "hush", "probe")

  pure def op(s: Core, id: int): Op = s.ops[id - 1]
  pure def ids(s: Core): Set[int] = 1.to(s.ops.length())
  pure def having(s: Core, id: int, o: Op): Core = { ...s, ops: s.ops.replaceAt(id - 1, o) }
  pure def without(l: List[int], id: int): List[int] = l.select(other => other != id)

  pure def passes(kind: str): bool = kind == "locale"
  pure def isWaiting(o: Op): bool = Set("waiting", "proven").contains(o.stage)
  pure def isWorking(o: Op): bool = not(o.isWaiting()) and o.stage != "done"
  pure def isBeside(o: Op): bool = Set("prove", "check").contains(o.stage)
  pure def hasLane(o: Op): bool = o.isWorking() and not(o.isBeside()) and not(Set("probe", "hush").contains(o.kind))
  pure def canStop(o: Op): bool = Set("run", "prove", "start", "check").contains(o.stage)
  pure def storesKey(kind: str): bool = Set("key", "bare").contains(kind)
  pure def changesSettings(kind: str): bool = Set("edit", "key", "locale", "listen").contains(kind)
  pure def visible(kind: str): bool = Set("edit", "locale", "listen").contains(kind)
  pure def hasOwnCheck(kind: str): bool = Set("key", "listen").contains(kind)

  pure def lane(s: Core): Set[int] = s.ids().filter(id => s.op(id).hasLane() and not(passes(s.op(id).kind)))
  pure def beside(s: Core): Set[int] = s.ids().filter(id => s.op(id).hasLane() and passes(s.op(id).kind))

  pure def settle(s: Core, id: int, verdict: str): Core = {
    ...s.having(id, { ...s.op(id), stage: "done", asked: false, verdict: verdict }),
    queue: s.queue.without(id),
    passing: s.passing.without(id),
    hushes: s.hushes.without(id),
  }
  pure def outdated(s: Core, o: Op): bool =
    o.kind == "edit" and s.changes.indices().exists(i => i >= o.base and s.changes[i] != o.by)

  pure def enter(s: Core, id: int, stage: str): Core = {
    ...s.having(id, { ...s.op(id), stage: stage, asked: false }),
    queue: s.queue.without(id),
    passing: s.passing.without(id),
    hushes: s.hushes.without(id),
  }

  pure def toFile(s: Core, id: int): Core =
    if (s.writer == NOBODY) { ...s.enter(id, "save"), writer: id }
    else { ...s.enter(id, "file"), writers: s.writers.append(id) }

  pure def fileFree(s: Core): Core = {
    if (s.writers.length() == 0) { ...s, writer: NOBODY }
    else {
      val after = s.writers.head()
      val rest = { ...s, writers: s.writers.tail(), writer: after }
      if (after > 0) rest.enter(after, "save") else rest
    }
  }

  pure def takeBack(s: Core, id: int, verdict: str): Core = {
    val o = s.op(id)
    if (o.isWaiting()) s.settle(id, verdict)
    else if (o.isWorking() and o.stop == "") s.having(id, { ...o, stop: verdict, asked: o.canStop() })
    else s
  }

  pure def replaceChecks(s: Core, by: int): Core =
    s.ids().filter(id => id != by and Set("prove", "proven").contains(s.op(id).stage))
      .fold(s, (t, id) => t.takeBack(id, "replaced"))

  pure def begin(s: Core, id: int): Core = {
    val o = s.op(id)
    if (s.outdated(o)) s.settle(id, "conflict")
    else if (storesKey(o.kind)) s.replaceChecks(id).enter(id, "key")
    else if (o.kind.changesSettings()) s.toFile(id)
    else s.enter(id, "run")
  }

  pure def listensStill(s: Core): bool =
    s.ids().exists(id => s.op(id).kind == "listen" and s.op(id).isWorking() and s.op(id).stop != "")
  pure def hushOpen(s: Core): bool =
    s.ids().exists(id => s.op(id).kind == "hush" and s.op(id).stage != "done")
  pure def hushRuns(s: Core): bool =
    s.ids().exists(id => s.op(id).kind == "hush" and s.op(id).isWorking())

  pure def startOne(s: Core): Core =
    if (s.hushes.length() > 0 and not(s.listensStill()) and not(s.hushRuns())) s.begin(s.hushes[0])
    else if (s.passing.length() > 0 and s.beside() == Set()
        and s.lane().forall(id => s.op(id).kind == "line")) s.begin(s.passing[0])
    else if (s.queue.length() > 0 and s.beside() == Set() and s.lane() == Set()
        and not(s.op(s.queue[0]).kind == "listen" and s.hushOpen())) s.begin(s.queue[0])
    else s

  pure def startWaiting(s: Core): Core = range(0, MOST + 1).foldl(s, (t, _) => t.startOne())

  pure def stopNow(s: Core, id: int): Core = {
    val starts = s.ids().filter(other => s.op(other).kind == "on" and s.op(other).stage != "done")
    val running = starts.exists(other => s.op(other).isWorking())
    val rest = starts.fold(s, (t, other) => t.takeBack(other, "cancelled"))
    val ahead = rest.queue.select(other => running and rest.op(other).kind == "off")
    val behind = rest.queue.select(other => not(running and rest.op(other).kind == "off"))
    { ...rest, queue: if (running) ahead.append(id).concat(behind) else rest.queue.append(id) }
  }

  pure def hushNow(s: Core, id: int): Core = {
    val starts = s.ids().filter(other => s.op(other).kind == "listen" and s.op(other).stage != "done")
    val rest = starts.fold(s, (t, other) => t.takeBack(other, "cancelled"))
    { ...rest, hushes: rest.hushes.append(id) }
  }

  pure def submitted(s: Core, by: int, kind: str, base: int): Core = {
    val id = s.ops.length() + 1
    val added = { ...s, ops: s.ops.append({
      by: by, kind: kind, base: base, stage: "waiting", stop: "", asked: false, proven: false, rekeyed: false,
      saved: 0, degraded: false, verdict: "",
    }) }
    if (s.frozen) added.settle(id, "interrupted")
    else if (kind == "probe") added.begin(id)
    else if (kind == "hush") added.hushNow(id)
    else if (passes(kind)) { ...added, passing: added.passing.append(id) }
    else if (kind == "off") added.stopNow(id)
    else { ...added, queue: added.queue.append(id) }
  }
  pure def kept(s: Core, id: int): Core = {
    val o = s.op(id)
    val revision = s.revision + 1
    val saved = {
      ...s.having(id, { ...o, saved: revision }),
      revision: revision,
      changes: if (visible(o.kind)) s.changes.append(o.by) else s.changes,
    }
    if (o.stop != "") saved.settle(id, o.stop) else saved.enter(id, "start")
  }

  pure def keptAsItWas(s: Core, id: int): Core =
    if (s.op(id).stop != "") s.settle(id, s.op(id).stop) else s.enter(id, "start")

  pure def nothingNew(s: Core, id: int): Core = {
    val o = s.op(id)
    if (o.stage == "key" and o.kind != "bare") s.toFile(id)
    else {
      val after = if (o.rekeyed) s.kept(id) else s.keptAsItWas(id)
      if (o.stage == "save") after.fileFree() else after
    }
  }

  pure def started(s: Core, id: int, ok: bool): Core = {
    val o = s.op(id)
    if (o.stop != "") s.settle(id, o.stop)
    else s.having(id, { ...o, stage: "check", degraded: not(ok) })
  }

  pure def answered(s: Core, id: int, ok: bool): Core = {
    val o = s.op(id)
    if (o.stage == "run") s.settle(id, "ran")
    else if (o.stage == "prove") {
      if (o.stop != "") s.settle(id, o.stop)
      else if (ok) { ...s.having(id, { ...o, stage: "proven", proven: true }), queue: s.queue.append(id) }
      else s.settle(id, "refused")
    }
    else if (o.stage == "key") {
      if (not(ok)) s.settle(id, "key not stored")
      else if (o.kind == "bare") s.kept(id)
      else s.having(id, { ...o, rekeyed: true }).toFile(id)
    }
    else if (o.stage == "save") {
      val after = if (ok) s.kept(id)
        else if (o.kind == "key") s.enter(id, "restore")
        else s.settle(id, "not saved")
      after.fileFree()
    }
    else if (o.stage == "restore") s.settle(id, if (ok) "not saved" else "key lost")
    else if (o.stage == "start") s.started(id, ok)
    else if (not(ok) and o.kind.hasOwnCheck()) s.settle(id, "unverified")
    else if (not(ok)) s.settle(id, "degraded")
    else s.settle(id, if (o.degraded) "degraded" else "applied")
  }

  pure def moved(d: Disk, before: Core, after: Core, ok: bool): Disk = {
    val written = if (ok) { ...d, file: d.prepared, saved: d.saved.union(Set(before.writer)) } else d
    if (after.writer == before.writer) d
    else if (after.writer == NOBODY) written
    else { ...written, prepared: written.file.union(Set(after.writer)) }
  }

  action outsideStays = all {
    written' = written, asItWas' = asItWas, newKeys' = newKeys, key' = key, proof' = proof, keyBefore' = keyBefore,
    lost' = lost, translating' = translating, listening' = listening,
  }

  action init = all {
    c' = {
      ops: [], queue: [], passing: [], hushes: [], frozen: false, revision: 1, changes: [],
      writer: NOBODY, writers: [],
    },
    disk' = { prepared: Set(), file: Set(), saved: Set() },
    keeps' = 0,
    looked' = Map(1 -> 0, 2 -> 0),
    written' = Set(), asItWas' = Set(), newKeys' = Set(), key' = 0, proof' = 0, keyBefore' = 0, lost' = false, translating' = false,
    listening' = false,
  }

  action submitOf(people: Set[int], kinds: Set[str]): bool = {
    nondet by = people.oneOf()
    nondet kind = kinds.oneOf()
    val after = c.submitted(by, kind, looked.get(by)).startWaiting()
    all {
      c.ops.length() < MOST,
      c' = after,
      disk' = disk.moved(c, after, false),
      keeps' = keeps,
      looked' = looked,
      outsideStays,
    }
  }

  action answer = {
    nondet id = c.ids().filter(id => c.op(id).isWorking() and c.op(id).stage != "file").oneOf()
    nondet ok = Set(true, false).oneOf()
    val o = c.op(id)
    val after = c.answered(id, ok).startWaiting()
    all {
      c' = after,
      disk' = disk.moved(c, after, ok and o.stage == "save"),
      keeps' = keeps,
      looked' = looked,
      written' = if (ok and (o.stage == "save" or (o.stage == "key" and o.kind == "bare")))
          written.union(Set(id)) else written,
      asItWas' = asItWas,
      newKeys' = if (ok and o.stage == "key") newKeys.union(Set(id)) else newKeys,
      key' = if (ok and o.stage == "key") id
          else if (ok and o.stage == "restore") keyBefore else key,
      keyBefore' = if (o.stage == "key") key else keyBefore,
      proof' = if (ok and (o.kind == "key" and o.stage == "save" or o.kind == "bare" and o.stage == "key"))
          id else proof,
      lost' = (lost or (o.stage == "restore" and not(ok))),
      translating' = if (o.stage == "run" and o.kind == "on") ok
          else if (o.stage == "run" and o.kind == "off") false else translating,
      listening' = if (o.stage == "check" and o.kind == "listen") true
          else if (o.stage == "run" and o.kind == "hush") false else listening,
    }
  }

  action anotherKeyIsKept = {
    nondet id = c.ids().filter(id => c.op(id).stage == "key").oneOf()
    val o = c.op(id)
    val after = (if (o.stop != "") c.settle(id, o.stop) else c.enter(id, "prove")).startWaiting()
    all {
      o.kind == "key", not(o.proven), key != 0,
      c' = after, disk' = disk.moved(c, after, false), keeps' = keeps, looked' = looked, outsideStays,
    }
  }

  action keyChangedOutside = {
    nondet id = c.ids().filter(id => c.op(id).stage == "key").oneOf()
    val after = c.settle(id, "replaced").startWaiting()
    all {
      c.op(id).proven,
      c' = after, disk' = disk.moved(c, after, false), keeps' = keeps, looked' = looked, outsideStays,
    }
  }

  action unchanged = {
    nondet id = c.ids().filter(id => Set("key", "save").contains(c.op(id).stage)).oneOf()
    val o = c.op(id)
    val ends = o.stage == "save" or o.kind == "bare"
    val after = c.nothingNew(id).startWaiting()
    all {
      c' = after,
      disk' = disk.moved(c, after, false),
      keeps' = keeps,
      looked' = looked,
      written' = if (ends and newKeys.contains(id)) written.union(Set(id)) else written,
      asItWas' = if (ends and not(newKeys.contains(id))) asItWas.union(Set(id)) else asItWas,
      newKeys' = newKeys,
      key' = if (o.stage == "key") id else key,
      keyBefore' = if (o.stage == "key") key else keyBefore,
      proof' = if (ends and Set("key", "bare").contains(o.kind)) id else proof,
      lost' = lost,
      translating' = translating,
      listening' = listening,
    }
  }

  action giveUp = {
    nondet id = c.ids().filter(id => c.op(id).asked).oneOf()
    val after = c.settle(id, c.op(id).stop).startWaiting()
    all {
      c' = after,
      disk' = disk.moved(c, after, false),
      keeps' = keeps,
      looked' = looked,
      written' = written, asItWas' = asItWas, newKeys' = newKeys, key' = key, proof' = proof, keyBefore' = keyBefore,
      lost' = lost, translating' = translating,
      listening' = (listening or c.op(id).kind == "listen"),
    }
  }

  action cancel = {
    nondet id = c.ids().oneOf()
    val after = c.takeBack(id, "cancelled").startWaiting()
    all { c' = after, disk' = disk.moved(c, after, false), keeps' = keeps, looked' = looked, outsideStays }
  }

  action keepAsked = {
    val keep = -(keeps + 1)
    val after = if (c.writer == NOBODY) { ...c, writer: keep } else { ...c, writers: c.writers.append(keep) }
    all {
      keeps < MOST,
      c' = after,
      disk' = disk.moved(c, after, false),
      keeps' = keeps + 1,
      looked' = looked,
      outsideStays,
    }
  }

  action keepAnswered = {
    nondet ok = Set(true, false).oneOf()
    val after = { ...c, revision: if (ok) c.revision + 1 else c.revision }.fileFree()
    all {
      c.writer < 0,
      c' = after,
      disk' = disk.moved(c, after, ok),
      keeps' = keeps,
      looked' = looked,
      outsideStays,
    }
  }

  action look = {
    nondet by = Set(1, 2).oneOf()
    all { looked' = looked.set(by, c.changes.length()), c' = c, disk' = disk, keeps' = keeps, outsideStays }
  }

  action changeElsewhere = all {
    c.changes.length() < MOST + 2,
    c' = { ...c, revision: c.revision + 1, changes: c.changes.append(0) },
    disk' = disk,
    keeps' = keeps,
    looked' = looked,
    outsideStays,
  }

  action shutDown = all {
    not(c.frozen),
    c' = c.ids().fold({ ...c, frozen: true }, (s, id) => s.takeBack(id, "interrupted")),
    disk' = disk,
    keeps' = keeps,
    looked' = looked,
    outsideStays,
  }

  action step = any {
    submitOf(BOTH, KINDS), submitOf(BOTH, KINDS), answer, answer, answer, unchanged, giveUp, cancel, look, changeElsewhere, shutDown,
    keepAsked, keepAnswered, anotherKeyIsKept, keyChangedOutside,
  }
  action keyStep = any {
    submitOf(BOTH, Set("key", "bare")), answer, answer, answer, answer,
    anotherKeyIsKept, anotherKeyIsKept, giveUp,
  }
  action crowdedStep = any {
    submitOf(BOTH, Set("edit", "key", "line", "on", "off", "locale")),
    submitOf(BOTH, Set("on", "off", "line", "listen", "hush")),
    answer, answer, unchanged, giveUp, look, keepAsked, keepAnswered, anotherKeyIsKept, keyChangedOutside,
  }
  action twoCommands = any {
    all { c.ops.length() < 2, submitOf(BOTH, KINDS) },
    all { c.changes.length() < 1, changeElsewhere },
    all { keeps < 1, keepAsked },
    answer, unchanged, giveUp, cancel, look, shutDown, keepAnswered, anotherKeyIsKept, keyChangedOutside,
  }

  action threeCommands = any {
    all { c.ops.length() < 3, submitOf(Set(1), KINDS) },
    answer, unchanged, giveUp, cancel, shutDown, anotherKeyIsKept, keyChangedOutside,
  }
  val everybodyIsAnswered = c.ids().exists(id => c.op(id).isWaiting()) implies
    c.ids().exists(id => c.op(id).kind != "probe" and or {
      c.op(id).isWorking() and not(c.op(id).isBeside()),
      c.op(id).kind == "listen" and c.op(id).asked,
    })
  val aHushWaitsOnlyForItsListen = c.ids().forall(hush =>
    (c.op(hush).kind == "hush" and c.op(hush).stage == "waiting") implies or {
      c.listensStill(),
      c.ids().exists(other => other < hush and c.op(other).kind == "hush" and c.op(other).isWorking()),
    })
  val resultsTellTheTruth = c.ids().forall(id => {
    val o = c.op(id)
    o.stage == "done" implies and {
      written.contains(id) == (o.saved > 0),
      Set("applied", "degraded", "unverified").contains(o.verdict) implies written.union(asItWas).contains(id),
      Set("not saved", "key lost", "key not stored", "conflict", "refused", "replaced").contains(o.verdict)
        implies not(written.contains(id)),
      o.verdict == "conflict" implies c.changes.indices().exists(i => i >= o.base and c.changes[i] != o.by),
    }
  })
  val keyAndSettingsAgree = or {
    lost and c.ids().exists(id => c.op(id).verdict == "key lost"),
    key == proof,
    c.ids().exists(id => c.op(id).kind == "key" and Set("file", "save", "restore").contains(c.op(id).stage)),
  }
  val aKeyNeverWinsOverALaterOne = c.ids().forall(late =>
    (storesKey(c.op(late).kind) and written.union(asItWas).contains(late)) implies (key == 0 or key >= late))
  val aCheckEndsWhenALaterKeyComes = c.ids().forall(id => c.op(id).stage == "prove" implies or {
    c.op(id).asked,
    c.ids().forall(late => (late > id and storesKey(c.op(late).kind)) implies c.op(late).stage == "waiting"
      or c.op(late).stage == "done"),
  })
  val aStartNeverWinsOverALaterStop = c.ids().forall(off =>
    (c.op(off).kind == "off" and c.op(off).verdict == "ran" and translating) implies
      c.ids().exists(on => on > off and c.op(on).kind == "on" and c.op(on).verdict == "ran"))
  val aListenNeverWinsOverALaterHush = c.ids().forall(hush =>
    (c.op(hush).kind == "hush" and c.op(hush).verdict == "ran" and listening) implies
      c.ids().exists(on => on > hush and c.op(on).kind == "listen" and c.op(on).stage == "done"))
  val aHushRunsAfterTheListenItEnds = c.ids().forall(hush =>
    (c.op(hush).kind == "hush" and c.op(hush).stage == "run") implies
      not(c.ids().exists(on => c.op(on).kind == "listen" and c.op(on).isWorking())))
  val nothingStartsAfterCancel = c.ids().forall(id =>
    (c.op(id).stage == "start" and c.op(id).stop != "") implies c.op(id).asked)
  val aRunningStartIsToldToStop = c.ids().forall(on => {
    val o = c.op(on)
    (o.kind == "on" and o.stage == "run" and not(o.asked)) implies
      not(c.ids().exists(off => off > on and c.op(off).kind == "off"))
  })
  val aRunningListenIsToldToStop = c.ids().forall(on => {
    val o = c.op(on)
    (o.kind == "listen" and Set("start", "check").contains(o.stage) and not(o.asked)) implies
      not(c.ids().exists(hush => hush > on and c.op(hush).kind == "hush"))
  })

  val aProbeBeginsWhenItIsGiven =
    c.ids().forall(id => c.op(id).kind == "probe" implies c.op(id).stage != "waiting")

  val revisionCountsWhatWasWritten =
    c.revision == 1 + written.size() + c.changes.select(by => by == 0).length()
      + disk.saved.filter(writer => writer < 0).size()

  val noSaveLosesAnother = disk.file == disk.saved
  val aSaveWaitsOnlyForAnother = and {
    c.writers.length() == 0 or c.writer != NOBODY,
    c.writer <= 0 or c.op(c.writer).stage == "save",
    c.ids().forall(id => c.op(id).stage == "save" implies c.writer == id),
    c.ids().forall(id => (c.op(id).stage == "file") == (c.writers.select(other => other == id).length() == 1)),
  }

  val changesNeverOverlap = and {
    c.lane().size() <= 1,
    c.beside().size() <= 1,
    c.beside().size() == 0 or c.lane().forall(id => c.op(id).kind == "line"),
  }

  val safe = and {
    everybodyIsAnswered, aHushWaitsOnlyForItsListen, resultsTellTheTruth, keyAndSettingsAgree,
    aStartNeverWinsOverALaterStop, aRunningStartIsToldToStop, nothingStartsAfterCancel,
    aListenNeverWinsOverALaterHush, aHushRunsAfterTheListenItEnds, aRunningListenIsToldToStop,
    revisionCountsWhatWasWritten, noSaveLosesAnother, aSaveWaitsOnlyForAnother,
    changesNeverOverlap, aProbeBeginsWhenItIsGiven, aKeyNeverWinsOverALaterOne, aCheckEndsWhenALaterKeyComes,
  }

  def ended(kind: str, verdict: str): bool = c.ids().exists(id => c.op(id).kind == kind and c.op(id).verdict == verdict)

  val overtaken = c.ids().exists(on => c.op(on).kind == "on" and c.op(on).asked
    and c.queue.length() > 1 and c.op(c.queue[0]).kind == "off")
  val savedYetCancelled = c.ids().exists(id => c.op(id).verdict == "cancelled" and c.op(id).saved > 0)
  val savedYetInterrupted = c.ids().exists(id => c.op(id).verdict == "interrupted" and c.op(id).saved > 0)
  val lostWhileStopping = c.ids().exists(id => c.op(id).verdict == "not saved" and c.op(id).stop != "")
  val ownEditIsFine = c.ids().exists(id => c.op(id).kind == "edit" and c.op(id).verdict == "applied"
    and c.op(id).base + 1 < c.changes.length())
  val appliedWithoutWriting = c.ids().exists(id => c.op(id).verdict == "applied" and asItWas.contains(id))
  val newKeyWithOldSettings = c.ids().exists(id => c.op(id).kind == "key" and c.op(id).verdict == "applied"
    and newKeys.contains(id) and c.changes.length() == 0)
  val commandWaitsForAKeep = c.writer < 0 and c.ids().exists(id => c.op(id).stage == "file")
  val keepWaitsForACommand = c.writer > 0 and c.writers.select(writer => writer < 0).length() > 0
  val savedAfterAKeep = disk.saved.exists(writer => writer < 0) and disk.saved.exists(writer => writer > 0)
  val conflicting = ended("edit", "conflict")
  val keyLost = ended("key", "key lost")
  val unverified = ended("key", "unverified")
  val provenAndKept = c.ids().exists(id => c.op(id).proven and c.op(id).verdict == "applied")
  val provenYetReplaced = c.ids().exists(id => c.op(id).proven and c.op(id).verdict == "replaced")
  val refused = ended("key", "refused")
  val provedBesideOthers = c.ids().exists(id => c.op(id).stage == "prove") and c.lane().size() > 0
  val passedALine = c.beside().size() > 0 and c.lane().size() > 0
  val checkedBesideOthers = c.ids().exists(id => c.op(id).stage == "check") and c.lane().size() > 0
  val hushWaitsForAListen = c.hushes.length() > 0 and c.listensStill()
  val hushPassesAChange = c.hushRuns() and c.lane().size() > 0
  val listensAgainAfterAHush = ended("hush", "ran") and c.ids().exists(on => c.op(on).kind == "listen"
    and c.op(on).stage == "check" and c.ids().exists(hush => hush < on and c.op(hush).kind == "hush"))
  val translatingAfterStop = translating and ended("off", "ran")
}
