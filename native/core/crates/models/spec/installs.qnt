module installs {
  type World = {
    installed: str,
    staged: str,
    backup: str,
    doomed: bool,
    doing: str,
    stopping: str,
    wants: bool,
    byUser: bool,
    closing: bool,
    known: str,
    told: str,
  }

  var c: World

  var hadWhole: bool
  var hurt: bool
  var released: bool

  pure def nextMove(w: World): str =
    if (w.staged == "whole" and w.installed == "none") "adopt"
    else if (w.staged == "whole" and w.backup == "none") "set aside"
    else if (w.installed != "none" and w.backup != "none") "drop backup"
    else if (w.installed == "none" and w.backup != "none") "restore"
    else "none"

  pure def moved(w: World): World = {
    val move = w.nextMove()
    if (move == "adopt") { ...w, installed: "whole", staged: "none" }
    else if (move == "set aside") { ...w, backup: w.installed, installed: "none" }
    else if (move == "drop backup") { ...w, backup: "none" }
    else { ...w, installed: w.backup, backup: "none" }
  }

  pure def tell(w: World): str =
    if (w.doing == "off") "off"
    else if (w.doing == "working") "downloading"
    else if (Set("asking", "removing").contains(w.doing)) "deleting"
    else w.known

  pure def rest(w: World): World = {
    val seen = { ...w, known: w.installed, stopping: "no" }
    if (w.closing) { ...seen, doing: "off", closing: false, wants: false }
    else if (w.wants) { ...seen, doing: if (w.installed == "whole") "idle" else "working", wants: false }
    else { ...seen, doing: "idle" }
  }

  action becomes(after: World): bool = all {
    c' = { ...after, told: after.tell() },
    hadWhole' = (after.installed == "whole" or hadWhole),
    hurt' = hurt,
    released' = released,
  }

  action init = all {
    c' = {
      installed: "none", staged: "none", backup: "none", doomed: false, doing: "off", stopping: "no",
      wants: false, byUser: false, closing: false, known: "none", told: "off",
    },
    hadWhole' = false,
    hurt' = false,
    released' = false,
  }

  action appStarts = all {
    c.doing == "off",
    becomes({ ...c, doing: "starting", known: "unchecked", doomed: false }),
  }

  action startEnds = all {
    c.doing == "starting", c.nextMove() == "none",
    becomes(c.rest()),
  }

  action filesMove = all {
    Set("starting", "working", "removing").contains(c.doing), c.nextMove() != "none",
    becomes(c.moved()),
  }

  action someoneAsks = all {
    Set("starting", "idle", "working").contains(c.doing), not(c.closing),
    becomes(
      if (c.doing == "idle") { ...c, wants: true, byUser: false }.rest()
      else if (c.doing == "working" and c.stopping == "no" or c.wants) c
      else { ...c, wants: true, byUser: false }),
  }

  action userDownloads = all {
    c.doing == "idle", c.installed != "whole",
    becomes({ ...c, doing: "working", byUser: true }),
  }

  action partArrives = all {
    c.doing == "working", c.stopping == "no", c.nextMove() == "none", c.installed != "whole", c.staged != "whole",
    becomes({ ...c, staged: "part" }),
  }

  action lastPartArrives = all {
    c.doing == "working", c.stopping == "no", c.nextMove() == "none", c.installed != "whole", c.staged == "part",
    becomes({ ...c, staged: "whole" }),
  }

  action workSucceeds = all {
    c.doing == "working", c.nextMove() == "none", c.installed == "whole",
    becomes(c.rest()),
  }

  action workFails = all {
    c.doing == "working", c.stopping == "no", c.nextMove() == "none", c.installed != "whole",
    becomes(c.rest()),
  }

  action workStops = all {
    c.doing == "working", c.stopping != "no", c.installed != "whole", c.nextMove() == "none",
    becomes({ ...c, staged: if (c.stopping == "discard") "none" else c.staged }.rest()),
  }

  action userCancels = all {
    c.doing == "working" and c.stopping == "no" or c.wants,
    becomes({ ...c, wants: false, stopping: if (c.doing == "working" and c.stopping == "no") "discard" else c.stopping }),
  }

  action nobodyNeedsItNow = {
    nondet forever = Set(true, false).oneOf()
    val how = if (forever) "discard" else "keep"
    all {
      c.doing == "working" and c.stopping == "no" or c.wants,
      becomes(
        if (c.byUser) c
        else { ...c, wants: false, stopping: if (c.doing == "working" and c.stopping == "no") how else c.stopping }),
    }
  }

  action userCloses = all {
    Set("starting", "idle", "working", "removing").contains(c.doing), not(c.closing),
    val closing = { ...c, closing: true, wants: false }
    becomes(
      if (c.doing == "idle") { ...closing, doing: "off", closing: false }
      else if (c.doing == "working" and c.stopping == "no") { ...closing, stopping: "keep" }
      else closing),
  }

  action userDeletes = all {
    c.doing == "idle",
    c' = { ...c, doing: "asking", told: "deleting" },
    hadWhole' = hadWhole, hurt' = hurt, released' = false,
  }

  action modelIsReleased = {
    nondet free = Set(true, false).oneOf()
    all {
      c.doing == "asking",
      val after = { ...c, doing: if (free) "removing" else "idle" }
      c' = { ...after, told: after.tell() },
      hadWhole' = hadWhole, hurt' = hurt, released' = free,
    }
  }

  action folderIsRemoved = all {
    c.doing == "removing", c.nextMove() == "none", c.installed != "none",
    c' = { ...c, installed: "none", doomed: true },
    hadWhole' = false, hurt' = hurt, released' = released,
  }

  action removalEnds = all {
    c.doing == "removing", c.nextMove() == "none", c.installed == "none",
    val after = { ...c, staged: "none", doomed: false }.rest()
    c' = { ...after, told: after.tell() },
    hadWhole' = hadWhole, hurt' = hurt, released' = false,
  }

  action userLooksAgain = all {
    c.doing == "idle",
    becomes(c.rest()),
  }

  action filesAreHurt = all {
    c.installed != "none", c.doing != "working", c.doing != "removing",
    c' = { ...c, installed: "part" },
    hadWhole' = false, hurt' = true, released' = released,
  }

  action stagingIsHurt = all {
    c.doing == "off", c.staged == "whole",
    c' = { ...c, staged: "part" },
    hadWhole' = (hadWhole and (c.installed == "whole" or c.backup == "whole")),
    hurt' = hurt, released' = released,
  }

  action processDies = {
    nondet halved = Set(true, false).oneOf()
    all {
      c.doing != "off",
      c' = {
        ...c, doing: "off", told: "off", stopping: "no", wants: false, byUser: false, closing: false,
        backup: if (halved and c.nextMove() == "drop backup") "part" else c.backup,
      },
      hadWhole' = hadWhole, hurt' = hurt, released' = false,
    }
  }

  action step = any {
    appStarts, startEnds, filesMove, someoneAsks, userDownloads, partArrives, lastPartArrives, workSucceeds, workFails, workStops,
    userCancels, nobodyNeedsItNow, userCloses, userDeletes, modelIsReleased, folderIsRemoved, removalEnds, userLooksAgain, filesAreHurt,
    stagingIsHurt, processDies,
  }

  action downloadStep = any {
    appStarts, startEnds, filesMove, someoneAsks, userDownloads, partArrives, lastPartArrives, workSucceeds, workStops,
    nobodyNeedsItNow, filesAreHurt, stagingIsHurt, processDies,
  }

  val installedIsWhole = (c.told == "whole" and not(hurt)) implies c.installed == "whole"
  val wholeIsNeverLost = hadWhole implies or { c.installed == "whole", c.staged == "whole", c.backup == "whole" }
  val nothingIsLeft = c.doing == "idle" implies c.nextMove() == "none" and not(c.doomed) and c.staged != "whole"
  val removedOnlyWhenReleased = c.doing == "removing" implies released
  val movesEnd = {
    val end = range(0, 4).foldl(c, (w, _) => if (w.nextMove() == "none") w else w.moved())
    end.nextMove() == "none" and end.backup == "none"
  }
  val theUsersWorkGoesOn = c.byUser and c.stopping == "keep" implies c.closing
  val safe = and { theUsersWorkGoesOn, installedIsWhole, wholeIsNeverLost, nothingIsLeft, removedOnlyWhenReleased, movesEnd }

  val replacedAfterCrash = c.doing == "starting" and c.staged == "whole" and c.backup != "none"
  val restored = c.doing == "starting" and c.nextMove() == "restore"
  val askedWhileStopping = c.stopping == "discard" and c.wants
  val goesOnLater = c.stopping == "keep" and c.wants and c.staged == "part"
  val deletedHalf = c.doing == "off" and c.doomed
  val repaired = hurt and c.told == "whole" and c.installed == "whole"
}
