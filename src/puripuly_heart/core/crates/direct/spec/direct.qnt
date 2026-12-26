module direct {
  const TARGETS: List[int]
  const PASSING_TIMES: Set[int]

  pure val OPENS_WITHIN = 60
  pure val STANDBY = 300
  pure val REST = 1000
  pure val SENT_WITHIN = 20
  pure val HANGOVER = 5
  pure val SOUND_STOPS = 3
  pure val ABANDONED = 43
  pure val SETTLED = 80
  pure val STALLED = 50
  pure val PAUSE = 12
  pure val NOTHING_NEW = 25
  pure val SENTENCE_SETTLES = 15
  pure val LONGEST_WAIT = 60
  pure val TAIL = 30
  pure val TAIL_AFTER_TEXT = 9

  type Session = {
    stage: str,
    leaving: bool,
    standbyFor: int,
    openingFor: int,
    queue: List[bool],
    writing: str,
    writingFor: int,
    tail: int,
    tailIn: int,
    used: bool,
    mustGo: bool,
    hasSpeech: bool,
    sentAgo: int,
    heardAgo: int,
    wroteAgo: int,
    failed: bool,
  }

  type Goal = { text: bool, textAgo: int, done: bool }

  type Core = {
    sessions: int -> Session,
    goals: int -> Goal,
    voice: str,
    beganSinceTick: bool,
    closed: bool,
    closedFor: int,
    speaking: bool,
    paused: bool,
    quiet: bool,
    stopped: bool,
    soundAgo: int,
    speechAgo: int,
    happened: List[str],
  }

  type Told = { connections: List[str], writing: List[bool], voice: str, happened: Set[str] }

  var c: Core
  var told: Told

  pure val NoSession = {
    stage: "none", leaving: false, standbyFor: -1, openingFor: 0, queue: [], writing: "", writingFor: 0,
    tail: 0, tailIn: 0, used: false, mustGo: false, hasSpeech: false, sentAgo: -1, heardAgo: -1, wroteAgo: 0, failed: false,
  }
  pure val NoGoal = { text: false, textAgo: 0, done: false }
  pure val targets = TARGETS.indices().map(i => TARGETS[i])

  pure def note(s: Core, what: str): Core = { ...s, happened: s.happened.append(what) }

  pure def having(s: Core, t: int, l: Session): Core = { ...s, sessions: s.sessions.set(t, l) }

  pure def change(s: Core, f: (Session) => Session): Core =
    { ...s, sessions: s.sessions.keys().mapBy(t => f(s.sessions.get(t))) }

  pure def each(s: Core, f: (Core, int) => Core): Core = TARGETS.foldl(s, f)

  pure def nameOf(t: int): str = if (t == 1) "first" else "second"

  pure def leave(s: Core, t: int): Core = {
    val l = s.sessions.get(t)
    s.having(t, { ...NoSession, leaving: l.leaving or Set("opening", "open").contains(l.stage), failed: l.failed })
  }

  pure def breakOff(s: Core, t: int, reason: str): Core = {
    val left = s.leave(t)
    left.having(t, { ...left.sessions.get(t), failed: true }).note(nameOf(t)).note(reason)
  }

  pure def open(l: Session): Session =
    { ...NoSession, stage: if (l.leaving) "waiting" else "opening", leaving: l.leaving, failed: l.failed }

  pure def prepare(s: Core): Core =
    s.change(l => if (l.stage == "none") { ...open(l), standbyFor: 0 } else l)

  pure def goOn(l: Session): Session =
    if (l.stage != "open" or l.writing != "") l
    else if (l.queue.length() > 0) {
      ...l,
      queue: l.queue.tail(), writing: if (l.queue.head()) "speech" else "sound", writingFor: 0,
      used: true, hasSpeech: l.hasSpeech or l.queue.head(), wroteAgo: 0,
    }
    else if (l.tail > 0 and l.tailIn <= 0) { ...l, tailIn: 1 }
    else l

  pure def startTails(s: Core): Core =
    s.change(l => if (l.hasSpeech) { ...l, tail: TAIL, tailIn: 1 } else l)

  pure def forget(s: Core, speech: bool): Core =
    if (not(speech)) s
    else { ...s, speaking: false }.change(l => { ...l, hasSpeech: false, tail: 0, sentAgo: -1 })

  pure def voiceActive(s: Core): bool = s.speechAgo >= 0 and s.speechAgo <= HANGOVER

  pure def carries(l: Session): bool = l.hasSpeech or l.queue.select(speech => speech).length() > 0

  pure def begin(s: Core): Core =
    if (s.voice == "none") { ...s, voice: "open", beganSinceTick: true }.note("began") else s

  pure def endVoice(s: Core, how: str): Core =
    if (s.voice == "none") s
    else {
      ...s, voice: "none", closed: false, closedFor: 0, goals: s.goals.keys().mapBy(_ => NoGoal),
    }.note(how)

  pure def complete(s: Core): Core = s.endVoice("complete").forget(not(s.voiceActive()))

  pure def goalSettled(s: Core, t: int): bool = {
    val l = s.sessions.get(t)
    val goal = s.goals.get(t)
    val since = if (goal.textAgo < s.closedFor) goal.textAgo else s.closedFor
    if (l.stage == "none" or not(l.carries())) true
    else if (l.stage != "open" or l.sentAgo < 0) false
    else or {
      s.closedFor >= LONGEST_WAIT,
      goal.text and (goal.textAgo >= SENTENCE_SETTLES or since >= NOTHING_NEW),
    }
  }

  pure def tryFinish(s: Core): Core =
    if (s.voice == "none" or not(s.closed)) s
    else {
      val goals = s.goals.keys().mapBy(t => { ...s.goals.get(t), done: s.goals.get(t).done or s.goalSettled(t) })
      val r = { ...s, goals: goals }
      if (targets.forall(t => goals.get(t).done)) r.complete() else r
    }

  pure def fanOut(s: Core, t: int, speech: bool): Core = {
    val known = s.sessions.get(t)
    if (known.stage == "none" and (not(speech) or known.failed)) s
    else {
      val l = if (known.stage == "none") open(known) else known
      if (not(l.used) and l.queue.length() == 0 and not(speech)) s
      else {
        val standbyFor = if (not(l.used) and l.queue.length() == 0) -1 else l.standbyFor
        val r = if (speech) s.begin() else s
        r.having(t, goOn({ ...l, standbyFor: standbyFor, queue: l.queue.append(speech) }))
      }
    }
  }

  pure def sound(s: Core, speech: bool): Core = {
    val awake = if (s.paused or s.quiet) s.change(l => { ...l, tail: 0 }) else s
    val burst = if (speech and not(s.speaking)) awake.change(l => { ...l, failed: false }) else awake
    val r = {
      ...burst,
      paused: false, quiet: false, soundAgo: 0, speaking: speech,
      speechAgo: if (speech) 0 else s.speechAgo,
    }
    if (r.voiceActive()) r.each((q, t) => q.fanOut(t, speech)) else r
  }

  pure def pause(s: Core): Core = {
    val left = { ...s, paused: true, speaking: false }.each((q, t) => {
      val l = q.sessions.get(t)
      if (l.stage == "none") q
      else if (not(l.used)) q.leave(t)
      else if (s.paused) q
      else q.having(t, { ...l, queue: [] })
    })
    if (s.paused) left
    else if (targets.exists(t => left.sessions.get(t).hasSpeech)) left.startTails()
    else if (left.voice == "open") left.endVoice("nothing")
    else left
  }

  pure def checkSessions(s: Core): Core =
    if (s.speechAgo < 0 or s.voiceActive()) s
    else s.each((q, t) => {
      val l = q.sessions.get(t)
      val ready = l.stage == "open"
      if (l.stage == "none" or not(l.carries())) q
      else if (ready and l.sentAgo >= 0) {
        val waited = if (l.sentAgo < s.speechAgo) l.sentAgo else s.speechAgo
        val silent = l.heardAgo < 0 or l.heardAgo > l.sentAgo
        if (silent and (waited >= STALLED or s.speechAgo >= SETTLED)) q.breakOff(t, "translation_stalled") else q
      }
      else if (s.speechAgo < SETTLED) q
      else q.breakOff(t, if (ready) "transport_failed" else "startup_failed")
    })

  pure def closeSource(s: Core): Core = {
    ...s,
    closed: true, closedFor: 0,
    goals: s.goals.keys().mapBy(t => { ...s.goals.get(t), done: s.goals.get(t).done or s.goals.get(t).text }),
  }

  pure def settle(s: Core): Core = {
    val r = s.checkSessions()
    val voice = r.voiceActive()
    if (r.voice == "open") {
      if (not(voice) and r.speechAgo >= ABANDONED) r.endVoice("nothing").forget(true) else r
    }
    else if (r.voice == "none") r
    else if (not(voice) and r.speechAgo >= SETTLED) r.complete()
    else {
      val heardEnough = targets.forall(t => not(r.goals.get(t).text) or r.goals.get(t).textAgo >= NOTHING_NEW)
      if (not(r.closed) and r.speechAgo >= PAUSE and heardEnough) r.closeSource().tryFinish()
      else r.tryFinish()
    }
  }

  pure def awaits(s: Core, l: Session): bool = or {
    l.hasSpeech and s.voice != "none",
    l.writing == "speech",
    l.queue.select(speech => speech).length() > 0,
  }

  pure def mayGo(s: Core, l: Session): bool = l.mustGo and not(s.voiceActive()) and not(s.awaits(l))

  pure def letGo(s: Core): Core = s.each((q, t) => if (q.mayGo(q.sessions.get(t))) q.leave(t) else q)

  pure def rests(s: Core, l: Session): bool = and {
    s.paused or s.quiet,
    l.stage == "open", l.used, l.tail == 0, l.writing == "", l.queue.length() == 0,
    not(s.awaits(l)),
  }

  pure def endOverdue(s: Core, t: int): Core = {
    val l = s.sessions.get(t)
    if (l.stage == "none") s
    else if (l.standbyFor >= STANDBY or (s.rests(l) and l.wroteAgo >= REST)) s.leave(t)
    else if (l.stage == "opening" and l.openingFor >= OPENS_WITHIN) s.breakOff(t, "startup_failed")
    else if (l.writing != "" and l.writingFor >= SENT_WITHIN) s.breakOff(t, "transport_failed")
    else if (l.stage == "open" and l.writing == "" and l.queue.length() == 0 and l.tail > 0 and l.tailIn <= 0)
      s.having(t, { ...l, tail: l.tail - 1, tailIn: 1, writing: "silence", writingFor: 0, used: true, wroteAgo: 0 })
    else s
  }

  pure def older(ago: int): int = if (ago < 0) ago else ago + 1

  pure def moment(s: Core): Core = {
    val aged = {
      ...s,
      beganSinceTick: false,
      soundAgo: older(s.soundAgo), speechAgo: older(s.speechAgo), closedFor: s.closedFor + 1,
      goals: s.goals.keys().mapBy(t => { ...s.goals.get(t), textAgo: s.goals.get(t).textAgo + 1 }),
    }.change(l => {
      ...l,
      standbyFor: older(l.standbyFor), openingFor: l.openingFor + 1, writingFor: l.writingFor + 1,
      tailIn: l.tailIn - 1, sentAgo: older(l.sentAgo), heardAgo: older(l.heardAgo),
      wroteAgo: l.wroteAgo + 1,
    })
    val overdue = aged.each((q, t) => q.endOverdue(t))
    val still = overdue.soundAgo >= SOUND_STOPS and not(overdue.paused) and not(overdue.quiet)
    val settled = if (still) { ...overdue, quiet: true }.startTails().settle() else overdue.settle()
    settled.letGo()
  }

  pure def connection(l: Session): str =
    if (l.leaving) "closing" else l.stage

  pure def tell(s: Core): Told = {
    connections: TARGETS.foldl([], (l, t) => l.append(connection(s.sessions.get(t)))),
    writing: TARGETS.foldl([], (l, t) => l.append(s.sessions.get(t).writing != "")),
    voice: s.voice,
    happened: s.happened.indices().map(i => s.happened[i]),
  }

  action happens(after: Core): bool = {
    val left = after.letGo()
    all {
      c' = left,
      told' = tell(left),
    }
  }

  val now = { ...c, happened: [] }

  action init = happens({
    sessions: targets.mapBy(_ => NoSession), goals: targets.mapBy(_ => NoGoal),
    voice: "none", closed: false, closedFor: 0, speaking: false, paused: true, quiet: false, stopped: false,
    soundAgo: -1, speechAgo: -1, beganSinceTick: false, happened: [],
  })

  action microphoneIsKnownToBeOpen = all { not(c.stopped), happens(now.prepare()) }

  action userSpeaks = all { not(c.stopped), happens(now.sound(true)) }

  action userFallsSilent = all { not(c.stopped), happens(now.sound(false)) }

  action mutedMicrophoneDelivers = all {
    not(c.stopped),
    happens(if (c.paused) now else now.sound(false)),
  }

  action userMutes = all { not(c.stopped), happens(now.pause()) }

  action programStops = all {
    not(c.stopped),
    happens({ ...now.each((q, t) => q.leave(t)).endVoice(if (c.voice == "shown") "stopped" else "nothing"), stopped: true }),
  }

  action serverIsReady = {
    nondet t = targets.oneOf()
    val l = c.sessions.get(t)
    all { l.stage == "opening", happens(now.having(t, goOn({ ...l, stage: "open" }))) }
  }

  action soundIsWritten = {
    nondet t = targets.oneOf()
    val l = c.sessions.get(t)
    val sentAgo = if (l.writing == "speech" and l.hasSpeech) l.writingFor else l.sentAgo
    all { l.writing != "", happens(now.having(t, goOn({ ...l, writing: "", sentAgo: sentAgo }))) }
  }

  action serverTranslates = {
    nondet t = targets.oneOf()
    val l = c.sessions.get(t)
    val goal = c.goals.get(t)
    val resting = (c.paused or c.quiet) and l.tail < TAIL_AFTER_TEXT
    val heard = {
      ...l,
      heardAgo: 0, tail: if (resting) TAIL_AFTER_TEXT else l.tail, tailIn: if (resting and l.tail == 0) 1 else l.tailIn,
    }
    val shown = { ...now.having(t, heard).begin(), voice: "shown" }
    val read = { ...shown, goals: shown.goals.set(t, { text: true, textAgo: 0, done: c.closed }) }
    all { l.stage == "open", l.hasSpeech, not(goal.text), not(goal.done), happens(read.tryFinish()) }
  }

  action serverMustGo = {
    nondet t = targets.oneOf()
    val l = c.sessions.get(t)
    all { l.stage == "open", not(l.mustGo), happens(now.having(t, { ...l, mustGo: true })) }
  }

  action sessionBreaks = {
    nondet t = targets.oneOf()
    val l = c.sessions.get(t)
    val reason = if (l.stage == "open") "transport_failed" else "startup_failed"
    all {
      l.stage == "open" or l.stage == "opening",
      happens(
        if (c.rests(l)) now.having(t, { ...NoSession, failed: l.failed })
        else now.having(t, { ...NoSession, failed: true }).note(nameOf(t)).note(reason)),
    }
  }

  action sessionIsGone = {
    nondet t = targets.oneOf()
    val l = c.sessions.get(t)
    all {
      l.leaving,
      happens(now.having(t, { ...l, leaving: false, stage: if (l.stage == "waiting") "opening" else l.stage, openingFor: 0 })),
    }
  }

  action timePasses = {
    nondet seconds = PASSING_TIMES.oneOf()
    all { not(c.stopped), happens(range(0, seconds * 10).foldl(now, (s, _) => s.moment())) }
  }

  pure def written(l: Session): Session =
    if (l.writing == "") l
    else {
      val speech = carries({ ...l, hasSpeech: false })
      val more = l.queue.length() > 0
      val before = if (l.writing == "speech" and l.hasSpeech) l.writingFor else l.sentAgo
      goOn({
        ...l,
        queue: [], writing: "", hasSpeech: l.hasSpeech or speech, sentAgo: if (speech) 0 else before,
        wroteAgo: if (more) 0 else l.wroteAgo,
      })
    }

  action serverKeepsUp = {
    nondet seconds = PASSING_TIMES.oneOf()
    all {
      not(c.stopped),
      happens(range(0, seconds * 10).foldl(now.change(written).letGo(), (s, _) => s.moment().change(written).letGo())),
    }
  }

  action step = any {
    microphoneIsKnownToBeOpen, userSpeaks, userFallsSilent, userMutes, mutedMicrophoneDelivers, programStops, serverIsReady, soundIsWritten,
    serverTranslates, serverMustGo, sessionBreaks, sessionIsGone, timePasses, serverKeepsUp,
  }

  action busyStep = any {
    userSpeaks, userFallsSilent, serverIsReady, soundIsWritten, serverTranslates, sessionBreaks, sessionIsGone, timePasses,
  }

  action mutingStep = any {
    microphoneIsKnownToBeOpen, userSpeaks, userMutes, mutedMicrophoneDelivers, serverIsReady, serverKeepsUp, serverTranslates, sessionBreaks,
    sessionIsGone,
  }

  action goodbyeStep = any {
    userSpeaks, userFallsSilent, serverIsReady, soundIsWritten, serverTranslates, serverMustGo, sessionIsGone,
    timePasses, serverKeepsUp,
  }

  val goodbyeIsQuiet = targets.forall(t => not(c.mayGo(c.sessions.get(t))))
  val restIsShort = targets.forall(t => {
    val l = c.sessions.get(t)
    (l.stage == "open" and c.paused and l.writing == "" and c.voice == "none") implies l.wroteAgo < 1200
  })
  val oneSession = targets.forall(t => {
    val l = c.sessions.get(t)
    (l.leaving implies Set("none", "waiting").contains(l.stage)) and (l.stage == "waiting" implies l.leaving)
  })
  val onlyOpenSessionsWrite = targets.forall(t => c.sessions.get(t).writing != "" implies c.sessions.get(t).stage == "open")
  val everythingEnds = c.voice != "none" implies and {
    c.speechAgo >= 0,
    c.speechAgo >= SETTLED implies c.beganSinceTick and c.moment().voice == "none",
  }
  val nothingAfterTheStop = c.stopped implies c.voice == "none" and targets.forall(t => c.sessions.get(t).stage == "none")
  val textIsShown = targets.exists(t => c.goals.get(t).text) implies c.voice == "shown"

  val safe = and { goodbyeIsQuiet, restIsShort, oneSession, onlyOpenSessionsWrite, everythingEnds, nothingAfterTheStop, textIsShown }

  val oneFailsAlone = told.happened.contains("first") and c.voice == "shown" and c.sessions.get(2).hasSpeech
  val waitsForTheOld = targets.exists(t => c.sessions.get(t).stage == "waiting" and c.sessions.get(t).queue.length() > 1)
  val bothTranslated = targets.forall(t => c.goals.get(t).text)
  val restedOpen = targets.exists(t => c.rests(c.sessions.get(t)) and c.sessions.get(t).wroteAgo >= 100)
  val stalled = told.happened.contains("translation_stalled")
  val waitsToGo = targets.exists(t => c.sessions.get(t).mustGo and c.goals.get(t).text)
}

module real {
  import direct(TARGETS = [1, 2], PASSING_TIMES = Set(1, 2, 5, 60)).*
}
