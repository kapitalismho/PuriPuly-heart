module cut {
  type Rule = { cloud: bool, smartTurn: bool }
  type Question = { pause: int, began: int }
  type Told = { what: str, silence: int, unfinished: bool }

  type Ear = {
    now: int,
    mode: str,
    proved: int,
    opened: int,
    silence: int,
    pause: int,
    pauseBegan: int,
    unfinished: bool,
    rule: Rule,
    nextRule: Rule,
    pauses: int,
    questions: Set[Question],
    told: List[Told],
  }

  pure val BLOCK = 32
  pure val HANGOVER = 512

  var e: Ear

  pure def limit(s: Ear): int = if (s.rule.cloud) 10000 else 6000
  pure def secondPause(s: Ear): int = if (s.rule.cloud) 192 else 128
  pure def silentFor(s: Ear): int = s.silence * BLOCK

  pure def tell(s: Ear, what: str, silence: int, unfinished: bool): Ear =
    { ...s, told: s.told.append({ what: what, silence: silence, unfinished: unfinished }) }

  pure def quiet(s: Ear): Ear =
    { ...s, mode: "quiet", proved: 0, silence: 0, unfinished: false, rule: s.nextRule }

  pure def endAs(s: Ear, what: str, after: str): Ear =
    { ...s.tell(what, s.silentFor(), s.unfinished).quiet(), mode: after }

  pure def endPause(s: Ear): Ear =
    if (s.now >= s.opened + s.limit()) s.endAs("deadline", "cut off") else s.endAs("pause", "quiet")

  pure def ring(s: Ear, until: int, after: int, enough: int): Ear = {
    val due = s.opened + after
    if (s.mode == "speaking" and s.now < due and due <= until and s.silentFor() >= enough)
      { ...s, now: due }.endPause()
    else s
  }

  pure def pass(s: Ear, milliseconds: int): Ear = {
    val until = s.now + milliseconds
    val first = s.ring(until, 4000, 192)
    val second = if (first.mode == "speaking") first.ring(until, 5000, s.secondPause()) else first
    val third = if (second.mode == "speaking") second.ring(until, s.limit(), 0) else second
    { ...third, now: until }
  }

  pure def begin(s: Ear, what: str, opened: int): Ear =
    { ...s.tell(what, 0, false), mode: "speaking", proved: 0, opened: opened, silence: 0, unfinished: false }

  pure def fallSilent(s: Ear): Ear =
    if (s.silence > 0) { ...s, silence: s.silence + 1 }
    else { ...s, silence: 1, pauses: s.pauses + 1, pause: s.pauses + 1, pauseBegan: s.now - BLOCK, unfinished: false }

  pure def ask(s: Ear): Ear =
    { ...s.tell("ask", 0, false), questions: s.questions.union(Set({ pause: s.pause, began: s.pauseBegan })) }

  pure def judge(s: Ear): Ear = {
    val age = s.now - s.opened
    val silent = s.silentFor()
    if (age >= s.limit()) s.endAs("deadline", "cut off")
    else if (silent == 0) s
    else if (age >= 5000) (if (silent >= s.secondPause()) s.endPause() else s)
    else if (age >= 4000) (if (silent >= 192) s.endPause() else s)
    else if (not(s.rule.smartTurn)) (if (silent >= HANGOVER) s.endPause() else s)
    else if (silent == 224) s.ask()
    else if (silent >= 800 or (silent >= 512 and not(s.unfinished))) s.endPause()
    else s
  }

  pure def hear(before: Ear, voiced: bool): Ear = {
    val s = before.pass(BLOCK)
    if (s.mode == "speaking")
      (if (voiced) { ...s, silence: 0, unfinished: false } else s.fallSilent()).judge()
    else if (s.mode == "cut off") {
      if (voiced) s.begin("continues", s.now - BLOCK)
      else if ((s.silence + 1) * BLOCK >= HANGOVER) s.quiet()
      else { ...s, silence: s.silence + 1 }
    }
    else if (not(voiced)) { ...s, proved: 0 }
    else {
      val first = if (s.proved == 0) { ...s, opened: s.now - BLOCK } else s
      if (s.proved == 2) first.begin("began", first.opened).judge() else { ...first, proved: s.proved + 1 }
    }
  }

  pure def fresh(s: Ear): Ear = { ...s, told: List() }
  pure def hearMany(s: Ear, blocks: int, voiced: bool): Ear =
    range(0, blocks).foldl(s.fresh(), (r, _) => r.hear(voiced))

  pure def answer(s: Ear, question: Question, complete: bool): Ear = {
    val rest = { ...s.fresh(), questions: s.questions.exclude(Set(question)) }
    if (s.mode == "speaking" and s.silence > 0 and question.pause == s.pause and s.now < question.began + 512)
      { ...rest, unfinished: not(complete) }
    else rest
  }

  pure def change(s: Ear, rule: Rule): Ear =
    if (s.mode == "speaking") { ...s.fresh(), nextRule: rule }
    else { ...s.fresh(), nextRule: rule, rule: rule, proved: 0 }

  pure def lose(s: Ear): Ear =
    if (s.mode == "speaking") s.fresh().endAs("interrupted", "quiet") else s.fresh().quiet()

  pure val Start = { cloud: false, smartTurn: true }

  action init = e' = {
    now: 0, mode: "quiet", proved: 0, opened: 0, silence: 0, pause: 0, pauseBegan: 0,
    unfinished: false, rule: Start, nextRule: Start, pauses: 0, questions: Set(), told: List(),
  }

  action someoneSpeaks(blocks) = e' = e.hearMany(blocks, true)
  action someoneIsSilent(blocks) = e' = e.hearMany(blocks, false)
  action noSoundArrives(milliseconds) = e' = e.fresh().pass(milliseconds)
  action smartTurnAnswers(question, complete) = e' = e.answer(question, complete)
  action userChangesService(cloud, judged) = e' = e.change({ cloud: cloud, smartTurn: judged })
  action soundIsLost = e' = e.lose()

  action sound = {
    nondet blocks = Set(1, 3, 6, 40, 90).oneOf()
    any { someoneSpeaks(blocks) }
  }
  action silence = {
    nondet blocks = Set(1, 2, 4, 6, 7, 9, 16).oneOf()
    any { someoneIsSilent(blocks) }
  }
  action nothing = {
    nondet milliseconds = Set(20, 300, 1100, 3100).oneOf()
    any { noSoundArrives(milliseconds) }
  }
  action answers = {
    nondet question = e.questions.oneOf()
    nondet complete = Bool.oneOf()
    any { smartTurnAnswers(question, complete) }
  }
  action changes = {
    nondet cloud = Bool.oneOf()
    nondet judged = Bool.oneOf()
    any { userChangesService(cloud, judged) }
  }

  action step = any { sound, silence, nothing, answers, changes, soundIsLost }
  action aShortSilence = {
    nondet blocks = Set(1, 6, 7, 9).oneOf()
    any { someoneIsSilent(blocks) }
  }
  action aShortSound = {
    nondet blocks = Set(1, 3, 40).oneOf()
    any { someoneSpeaks(blocks) }
  }
  action pausingStep =
    if (e.mode == "speaking" and e.silentFor() >= 224) any { aShortSilence, answers, answers, aShortSound, changes }
    else if (e.mode == "speaking") any { aShortSilence, aShortSilence, aShortSound }
    else aShortSound

  invariant neverTooLong = e.mode == "speaking" implies e.now - e.opened < e.limit()
  invariant heldOnlyForAReason =
    (e.mode == "speaking" and e.rule.smartTurn and e.silentFor() >= 512) implies e.unfinished
  invariant neverHeldForever = e.mode == "speaking" implies e.silentFor() < 800

  observation heldByJudge = e.mode == "speaking" and e.silentFor() >= 512
  observation cutWhileSpeaking = e.told.length() > 0 and e.told[e.told.length() - 1].what == "continues"
  observation oldQuestionOpen = e.questions.exists(q => q.pause != e.pause)
}
