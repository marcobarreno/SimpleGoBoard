/**
 * SimpleGoBoard main application controller.
 * Manages game state, move history & branching, Human vs AI / Watch AI vs AI / 2-Player modes,
 * Web Worker neural network & MCTS orchestration, live overlays, win-rate chart, and SGF export.
 */

import { BLACK, Board, EMPTY, PASS_MOVE, WHITE, exportSgf, groupAndLiberties, moveToGtp } from "./board.js";
import { pickBalancedOpeningMove } from "./agents.js";
import { BoardRenderer, StoneAudio } from "./renderer.js";

const BUILTIN_BOTS = [
  {
    id: "builtin:ab2",
    kind: "ab2",
    name: "Alpha-Beta 2-ply",
    shortName: "AB-2ply",
    eloLabel: "~986 Elo",
    description: "Classic 2-ply alpha-beta search with liberty & territory heuristics.",
  },
  {
    id: "builtin:greedy",
    kind: "greedy",
    name: "Greedy Capture Bot",
    shortName: "Greedy",
    eloLabel: "~650 Elo",
    description: "Beginner tactical bot that prioritizes immediate captures and liberties.",
  },
  {
    id: "builtin:random",
    kind: "random",
    name: "Random Legal Bot",
    shortName: "Random",
    eloLabel: "~400 Elo",
    description: "Plays random legal non-eye-filling moves.",
  },
];

const DEFAULT_CHAMP_ID = "v5_az_res24x2_boot";
const DEFAULT_RIVAL_ID = "v5_ppo_res24x2_33k";

class SimpleGoApp {
  constructor() {
    this.manifest = null;
    this.modelsById = new Map();

    // Game mode & player configs
    this.mode = "human-vs-ai"; // "human-vs-ai" | "ai-vs-ai" | "human-vs-human"
    this.blackChoice = "human";
    this.whiteChoice = DEFAULT_CHAMP_ID;
    this.blackSims = 32;
    this.whiteSims = 32;
    this.evalSymmetries = 8;
    this.variedOpening = true;

    // Game history: snapshots[k] is state AFTER k moves (snapshots[0] = empty board)
    this.snapshots = [];
    this.viewPly = 0;
    this.gameOver = false;
    this.resultText = "";
    this.resignedBy = 0;
    this.deadMask = new Uint8Array(81);

    // AI worker & async sequencing
    this.worker = new Worker("./js/ai-worker.js", { type: "module" });
    this.worker.onmessage = (e) => this._onWorkerMessage(e.data);
    this.worker.onerror = (e) => {
      console.error("AI Worker error:", e);
      this._setThinking(false);
    };
    this.reqSeq = 0;
    this.activeMoveReqId = null;
    this.activeAnalysisReqId = null;
    this.gameGeneration = 0; // increments on reset/undo/branch to ignore stale responses

    // Watch mode autoplay
    this.watchRunning = false;
    this.watchTimer = null;
    this.watchDelayMs = 500;

    // Visual overlays & hint
    this.overlayMode = "none";
    this.showMoveNumbers = false;
    this.liveAnalysis = null; // analysis for currently viewed ply
    this.hintMove = -1;

    this.audio = new StoneAudio();
    this.canvas = document.getElementById("go-board");
    this.renderer = new BoardRenderer(this.canvas);

    this._bindElements();
    this._bindEvents();
    this._handleResize();
    window.addEventListener("resize", () => this._handleResize());
  }

  _bindElements() {
    this.el = {
      modeSwitcher: document.getElementById("mode-switcher"),
      turnDot: document.getElementById("turn-dot"),
      turnText: document.getElementById("turn-text"),
      thinkingPill: document.getElementById("thinking-pill"),
      thinkingLabel: document.getElementById("thinking-label"),
      capturesText: document.getElementById("captures-text"),
      boardBanner: document.getElementById("board-banner"),
      bannerText: document.getElementById("banner-text"),
      bannerActions: document.getElementById("banner-actions"),
      humanToolbar: document.getElementById("human-toolbar"),
      watchToolbar: document.getElementById("watch-toolbar"),
      btnUndo: document.getElementById("btn-undo"),
      btnPass: document.getElementById("btn-pass"),
      btnResign: document.getElementById("btn-resign"),
      btnHint: document.getElementById("btn-hint"),
      btnNewGame: document.getElementById("btn-new-game"),
      btnPlayPause: document.getElementById("btn-play-pause"),
      btnStep: document.getElementById("btn-step"),
      btnNewMatch: document.getElementById("btn-new-match"),
      watchSpeed: document.getElementById("watch-speed"),
      btnMoveNums: document.getElementById("btn-move-nums"),
      btnSound: document.getElementById("btn-sound"),
      btnSgf: document.getElementById("btn-sgf"),
      btnSwapSides: document.getElementById("btn-swap-sides"),
      rowBlack: document.getElementById("row-black"),
      rowWhite: document.getElementById("row-white"),
      selectBlack: document.getElementById("select-black"),
      selectWhite: document.getElementById("select-white"),
      simsBlack: document.getElementById("sims-black"),
      simsWhite: document.getElementById("sims-white"),
      eloBlack: document.getElementById("elo-black"),
      eloWhite: document.getElementById("elo-white"),
      descBlack: document.getElementById("desc-black"),
      descWhite: document.getElementById("desc-white"),
      chkSym8: document.getElementById("chk-sym8"),
      wrapVariedOpening: document.getElementById("wrap-varied-opening"),
      chkVariedOpening: document.getElementById("chk-varied-opening"),
      timingText: document.getElementById("timing-text"),
      winBlackPct: document.getElementById("win-black-pct"),
      winWhitePct: document.getElementById("win-white-pct"),
      scoreEstText: document.getElementById("score-est-text"),
      winbarFill: document.getElementById("winbar-fill"),
      winrateSvg: document.getElementById("winrate-svg"),
      topCandidates: document.getElementById("top-candidates"),
      overlaySwitcher: document.getElementById("overlay-switcher"),
      overlayNote: document.getElementById("overlay-note"),
      scoreBreakdown: document.getElementById("score-breakdown"),
      plyCounter: document.getElementById("ply-counter"),
      navFirst: document.getElementById("nav-first"),
      navPrev: document.getElementById("nav-prev"),
      navNext: document.getElementById("nav-next"),
      navLast: document.getElementById("nav-last"),
      moveList: document.getElementById("move-list"),
    };
  }

  _bindEvents() {
    // Mode switching
    this.el.modeSwitcher.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-mode]");
      if (!btn) return;
      this.setMode(btn.dataset.mode);
    });

    // Canvas hover & click
    this.canvas.addEventListener("mousemove", (e) => {
      if (!this._canHumanPlayNow() && !this._canMarkDeadNow()) {
        if (this.renderer.hoverPt !== -1) {
          this.renderer.hoverPt = -1;
          this._renderBoard();
        }
        return;
      }
      const pt = this.renderer.xyToPoint(e.clientX, e.clientY);
      if (pt !== this.renderer.hoverPt) {
        this.renderer.hoverPt = pt;
        this._renderBoard();
      }
    });

    this.canvas.addEventListener("mouseleave", () => {
      if (this.renderer.hoverPt !== -1) {
        this.renderer.hoverPt = -1;
        this._renderBoard();
      }
    });

    this.canvas.addEventListener("click", (e) => {
      const pt = this.renderer.xyToPoint(e.clientX, e.clientY);
      if (pt < 0) return;
      if (this._canMarkDeadNow()) {
        this._toggleDeadGroupAt(pt);
        return;
      }
      if (!this._canHumanPlayNow()) return;
      const board = this._liveBoard();
      if (!board.isLegal(pt)) return;
      this._applyHumanMove(pt);
    });

    // Human action buttons
    this.el.btnUndo.addEventListener("click", () => this.undoMove());
    this.el.btnPass.addEventListener("click", () => {
      if (this._canHumanPlayNow()) this._applyHumanMove(PASS_MOVE);
    });
    this.el.btnResign.addEventListener("click", () => this.resignGame());
    this.el.btnHint.addEventListener("click", () => this.requestHint());
    this.el.btnNewGame.addEventListener("click", () => this.resetGame());

    // Watch controls
    this.el.btnPlayPause.addEventListener("click", () => this.toggleWatchAutoplay());
    this.el.btnStep.addEventListener("click", () => this.stepAIMove());
    this.el.btnNewMatch.addEventListener("click", () => this.resetGame());
    this.el.watchSpeed.addEventListener("change", () => {
      this.watchDelayMs = parseInt(this.el.watchSpeed.value, 10) || 500;
    });

    // Toggles
    this.el.btnMoveNums.addEventListener("click", () => {
      this.showMoveNumbers = !this.showMoveNumbers;
      this.el.btnMoveNums.classList.toggle("active", this.showMoveNumbers);
      this._renderBoard();
    });
    this.el.btnSound.addEventListener("click", () => {
      this.audio.enabled = !this.audio.enabled;
      this.el.btnSound.classList.toggle("active", this.audio.enabled);
    });
    this.el.btnSgf.addEventListener("click", () => this.downloadSgf());

    // Player selectors & swap
    this.el.selectBlack.addEventListener("change", () => {
      this.blackChoice = this.el.selectBlack.value;
      const m = this.modelsById.get(this.blackChoice);
      if (m && m.supportsMcts) {
        this.blackSims = m.defaultSims || 0;
        this.el.simsBlack.value = String(this.blackSims);
      }
      this._syncModeFromSelectors();
      this._updatePlayerCards();
      this._maybeTriggerAITurn();
    });
    this.el.selectWhite.addEventListener("change", () => {
      this.whiteChoice = this.el.selectWhite.value;
      const m = this.modelsById.get(this.whiteChoice);
      if (m && m.supportsMcts) {
        this.whiteSims = m.defaultSims || 0;
        this.el.simsWhite.value = String(this.whiteSims);
      }
      this._syncModeFromSelectors();
      this._updatePlayerCards();
      this._maybeTriggerAITurn();
    });
    this.el.simsBlack.addEventListener("change", () => {
      this.blackSims = parseInt(this.el.simsBlack.value, 10) || 0;
      this._updatePlayerCards();
    });
    this.el.simsWhite.addEventListener("change", () => {
      this.whiteSims = parseInt(this.el.simsWhite.value, 10) || 0;
      this._updatePlayerCards();
    });
    this.el.btnSwapSides.addEventListener("click", () => {
      [this.blackChoice, this.whiteChoice] = [this.whiteChoice, this.blackChoice];
      [this.blackSims, this.whiteSims] = [this.whiteSims, this.blackSims];
      this._syncSelectors();
      this._updatePlayerCards();
      this.resetGame();
    });

    this.el.chkSym8.addEventListener("change", () => {
      this.evalSymmetries = this.el.chkSym8.checked ? 8 : 1;
    });
    this.el.chkVariedOpening.addEventListener("change", () => {
      this.variedOpening = this.el.chkVariedOpening.checked;
    });

    // Overlay switcher
    this.el.overlaySwitcher.addEventListener("click", (e) => {
      const btn = e.target.closest("button[data-overlay]");
      if (!btn) return;
      this.setOverlay(btn.dataset.overlay);
    });

    // History navigation
    this.el.navFirst.addEventListener("click", () => this.goToPly(0));
    this.el.navPrev.addEventListener("click", () => this.goToPly(this.viewPly - 1));
    this.el.navNext.addEventListener("click", () => this.goToPly(this.viewPly + 1));
    this.el.navLast.addEventListener("click", () => this.goToPly(this.snapshots.length - 1));

    // Keyboard shortcuts for reviewing moves
    window.addEventListener("keydown", (e) => {
      if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        this.goToPly(this.viewPly - 1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        this.goToPly(this.viewPly + 1);
      }
    });
  }

  _handleResize() {
    const col = this.canvas.closest(".board-column");
    const avail = col ? col.clientWidth - 24 : 540;
    const vhLimit = Math.max(320, window.innerHeight - 230);
    const size = Math.min(avail, vhLimit, 580);
    this.renderer.resize(size);
    this._renderBoard();
  }

  async init() {
    const res = await fetch("./models/manifest.json");
    if (!res.ok) throw new Error(`Failed to load models/manifest.json (${res.status})`);
    this.manifest = await res.json();
    for (const m of this.manifest.models) {
      this.modelsById.set(m.id, m);
    }

    this._populateSelect(this.el.selectBlack);
    this._populateSelect(this.el.selectWhite);
    this._syncSelectors();
    this._updatePlayerCards();
    this.resetGame();

    // Warm-load the #1 champion in the worker so the first move is instant
    const champ = this.modelsById.get(DEFAULT_CHAMP_ID);
    if (champ) {
      this.worker.postMessage({
        type: "load",
        reqId: ++this.reqSeq,
        modelId: champ.id,
        metaFile: champ.metaFile,
        weightsFile: champ.weightsFile,
      });
    }
  }

  _populateSelect(selectEl) {
    selectEl.innerHTML = "";
    const optHuman = document.createElement("option");
    optHuman.value = "human";
    optHuman.textContent = "Human Player";
    selectEl.appendChild(optHuman);

    const v5Group = document.createElement("optgroup");
    v5Group.label = "GammaGo v5 Champions";
    const v4Group = document.createElement("optgroup");
    v4Group.label = "GammaGo v4 Neural Nets";
    const v3Group = document.createElement("optgroup");
    v3Group.label = "GammaGo v3 Neural Nets";

    for (const m of this.manifest.models) {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = `${m.name} (${m.eloRaw} Elo)`;
      if (m.family === "v5") v5Group.appendChild(opt);
      else if (m.family === "v4") v4Group.appendChild(opt);
      else v3Group.appendChild(opt);
    }
    if (v5Group.children.length > 0) selectEl.appendChild(v5Group);
    if (v4Group.children.length > 0) selectEl.appendChild(v4Group);
    if (v3Group.children.length > 0) selectEl.appendChild(v3Group);

    const classicGroup = document.createElement("optgroup");
    classicGroup.label = "Classic Baselines";
    for (const b of BUILTIN_BOTS) {
      const opt = document.createElement("option");
      opt.value = b.id;
      opt.textContent = `${b.name} (${b.eloLabel})`;
      classicGroup.appendChild(opt);
    }
    selectEl.appendChild(classicGroup);
  }

  _syncSelectors() {
    this.el.selectBlack.value = this.blackChoice;
    this.el.selectWhite.value = this.whiteChoice;
    this.el.simsBlack.value = String(this.blackSims);
    this.el.simsWhite.value = String(this.whiteSims);
  }

  _syncModeFromSelectors() {
    const bHuman = this.blackChoice === "human";
    const wHuman = this.whiteChoice === "human";
    if (bHuman && wHuman) this.mode = "human-vs-human";
    else if (!bHuman && !wHuman) this.mode = "ai-vs-ai";
    else this.mode = "human-vs-ai";
    this._updateModeUI();
  }

  setMode(newMode) {
    this._stopWatchAutoplay();
    this.mode = newMode;

    if (newMode === "human-vs-ai") {
      if (this.blackChoice !== "human" && this.whiteChoice !== "human") {
        this.blackChoice = "human";
        this.whiteChoice = DEFAULT_CHAMP_ID;
        this.whiteSims = 32;
      } else if (this.blackChoice === "human" && this.whiteChoice === "human") {
        this.whiteChoice = DEFAULT_CHAMP_ID;
        this.whiteSims = 32;
      }
    } else if (newMode === "ai-vs-ai") {
      if (this.blackChoice === "human") {
        this.blackChoice =
          this.whiteChoice === DEFAULT_CHAMP_ID ? DEFAULT_RIVAL_ID : DEFAULT_CHAMP_ID;
        this.blackSims = 32;
      }
      if (this.whiteChoice === "human") {
        this.whiteChoice =
          this.blackChoice === DEFAULT_CHAMP_ID ? DEFAULT_RIVAL_ID : DEFAULT_CHAMP_ID;
        this.whiteSims = 32;
      }
    } else {
      this.blackChoice = "human";
      this.whiteChoice = "human";
    }

    this._syncSelectors();
    this._updateModeUI();
    this._updatePlayerCards();
    this.resetGame();
  }

  _updateModeUI() {
    for (const btn of this.el.modeSwitcher.querySelectorAll("button[data-mode]")) {
      const isAct = btn.dataset.mode === this.mode;
      btn.classList.toggle("active", isAct);
      btn.setAttribute("aria-selected", String(isAct));
    }
    const isWatch = this.mode === "ai-vs-ai";
    this.el.humanToolbar.style.display = isWatch ? "none" : "flex";
    this.el.watchToolbar.style.display = isWatch ? "flex" : "none";
    this.el.wrapVariedOpening.style.display = isWatch ? "inline-flex" : "none";
  }

  _eloBadgeFor(choice, sims) {
    if (choice === "human") return { text: "Human", muted: true };
    const bot = BUILTIN_BOTS.find((b) => b.id === choice);
    if (bot) return { text: bot.eloLabel, muted: true };
    const m = this.modelsById.get(choice);
    if (!m) return { text: "AI", muted: true };
    if (!m.supportsMcts || sims <= 0) return { text: `${m.eloRaw} Elo`, muted: false };
    if (sims >= 64 && m.eloM64) return { text: `~${sims > 64 ? m.eloM64 + 30 : m.eloM64} Elo`, muted: false };
    if (sims >= 32 && m.eloM32) return { text: `${m.eloM32} Elo`, muted: false };
    const est = m.eloM32 ? Math.round((m.eloRaw + m.eloM32) / 2) : m.eloRaw + 75;
    return { text: `~${est} Elo`, muted: false };
  }

  _descFor(choice) {
    if (choice === "human") return "Click any legal intersection to place a stone.";
    const bot = BUILTIN_BOTS.find((b) => b.id === choice);
    if (bot) return bot.description;
    const m = this.modelsById.get(choice);
    return m ? `${m.archLabel}. ${m.description}` : "";
  }

  _playerNameFor(choice, sims) {
    if (choice === "human") return "Human";
    const bot = BUILTIN_BOTS.find((b) => b.id === choice);
    if (bot) return bot.shortName;
    const m = this.modelsById.get(choice);
    if (!m) return choice;
    if (m.supportsMcts && sims > 0) return `${m.shortName}+M${sims}`;
    return m.shortName;
  }

  _buildWorkerPlayerCfg(color) {
    const choice = color === BLACK ? this.blackChoice : this.whiteChoice;
    const sims = color === BLACK ? this.blackSims : this.whiteSims;
    if (choice === "human") return null;
    if (choice.startsWith("builtin:")) {
      return { kind: choice.slice("builtin:".length) };
    }
    const m = this.modelsById.get(choice);
    if (!m) return null;
    return {
      kind: "nn",
      modelId: m.id,
      metaFile: m.metaFile,
      weightsFile: m.weightsFile,
      mctsSims: m.supportsMcts ? sims : 0,
      evalSymmetries: this.evalSymmetries,
      temperature: 0.0,
    };
  }

  _updatePlayerCards() {
    const bModel = this.modelsById.get(this.blackChoice);
    const wModel = this.modelsById.get(this.whiteChoice);

    this.el.simsBlack.classList.toggle("hidden", !(bModel && bModel.supportsMcts));
    this.el.simsWhite.classList.toggle("hidden", !(wModel && wModel.supportsMcts));

    const bBadge = this._eloBadgeFor(this.blackChoice, this.blackSims);
    this.el.eloBlack.textContent = bBadge.text;
    this.el.eloBlack.classList.toggle("muted", bBadge.muted);
    this.el.descBlack.textContent = this._descFor(this.blackChoice);

    const wBadge = this._eloBadgeFor(this.whiteChoice, this.whiteSims);
    this.el.eloWhite.textContent = wBadge.text;
    this.el.eloWhite.classList.toggle("muted", wBadge.muted);
    this.el.descWhite.textContent = this._descFor(this.whiteChoice);

    const curBoard = this._viewedBoard();
    if (curBoard) {
      this.el.rowBlack.classList.toggle("active-turn", !this.gameOver && curBoard.toPlay === BLACK);
      this.el.rowWhite.classList.toggle("active-turn", !this.gameOver && curBoard.toPlay === WHITE);
    }
  }

  _liveBoard() {
    return this.snapshots[this.snapshots.length - 1].board;
  }

  _viewedBoard() {
    const snap = this.snapshots[this.viewPly];
    return snap ? snap.board : null;
  }

  _isViewingLive() {
    return this.viewPly === this.snapshots.length - 1;
  }

  _isHumanTurn(board) {
    const choice = board.toPlay === BLACK ? this.blackChoice : this.whiteChoice;
    return choice === "human";
  }

  _canHumanPlayNow() {
    if (this.gameOver || !this._isViewingLive() || this.activeMoveReqId !== null) return false;
    return this._isHumanTurn(this._liveBoard());
  }

  _canMarkDeadNow() {
    return this.gameOver && !this.resignedBy && this._isViewingLive();
  }

  _hasDeadStones() {
    for (let i = 0; i < 81; i++) if (this.deadMask[i]) return true;
    return false;
  }

  _recomputeFinalResult(board) {
    if (this.resignedBy) return;
    const br = board.areaBreakdown(this.deadMask);
    const absScore = Math.abs(br.score).toFixed(1);
    if (br.score > 0) this.resultText = `B+${absScore}`;
    else if (br.score < 0) this.resultText = `W+${absScore}`;
    else this.resultText = "Draw";
  }

  _toggleDeadGroupAt(pt) {
    const board = this._liveBoard();
    if (board.grid[pt] === EMPTY) return;
    const { stones } = groupAndLiberties(board.grid, pt);
    const nextVal = this.deadMask[pt] ? 0 : 1;
    for (let i = 0; i < stones.length; i++) {
      this.deadMask[stones[i]] = nextVal;
    }
    this._recomputeFinalResult(board);
    this._refreshAllUI();
  }

  resetGame() {
    this._stopWatchAutoplay();
    this.gameGeneration += 1;
    this.activeMoveReqId = null;
    this.activeAnalysisReqId = null;
    this._setThinking(false);

    const startBoard = Board.empty(5.5, 180);
    this.snapshots = [
      {
        board: startBoard,
        move: -1,
        color: 0,
        winProbBlack: 0.5,
        scoreEstBlack: null,
        policy: null,
        ownershipBlack: null,
        topCandidates: [],
        elapsedMs: null,
        moveNumberMap: new Int16Array(81),
      },
    ];
    this.viewPly = 0;
    this.gameOver = false;
    this.resultText = "";
    this.resignedBy = 0;
    this.deadMask.fill(0);
    this.hintMove = -1;
    this.liveAnalysis = null;
    this.el.timingText.textContent = "—";
    if (this.overlayMode === "area") {
      this.setOverlay("none");
    }

    this._refreshAllUI();
    if (this.mode === "human-vs-ai") {
      this._maybeTriggerAITurn();
    }
  }

  _commitMove(move, aiResult = null) {
    const prevSnap = this.snapshots[this.snapshots.length - 1];
    const color = prevSnap.board.toPlay;
    const nextBoard = prevSnap.board.copy();
    const captured = nextBoard.playInPlace(move);

    const numMap = new Int16Array(prevSnap.moveNumberMap);
    // Clear captured stone numbers and record new stone move number
    for (let i = 0; i < 81; i++) {
      if (nextBoard.grid[i] === 0) numMap[i] = 0;
    }
    if (move >= 0 && move < 81) {
      numMap[move] = nextBoard.moveCount;
    }

    // Store policy/ownership on the pre-move snapshot if AI provided it for that decision
    if (aiResult) {
      prevSnap.policy = aiResult.policy || prevSnap.policy;
      prevSnap.topCandidates = aiResult.topCandidates || prevSnap.topCandidates;
    }

    const snap = {
      board: nextBoard,
      move,
      color,
      winProbBlack: aiResult ? aiResult.winProbBlack : prevSnap.winProbBlack,
      scoreEstBlack: aiResult ? aiResult.scoreEstBlack : prevSnap.scoreEstBlack,
      policy: null,
      ownershipBlack: aiResult ? aiResult.ownershipBlack : prevSnap.ownershipBlack,
      topCandidates: aiResult ? aiResult.topCandidates || [] : [],
      elapsedMs: aiResult ? aiResult.elapsedMs : null,
      moveNumberMap: numMap,
    };

    this.snapshots.push(snap);
    this.viewPly = this.snapshots.length - 1;
    this.hintMove = -1;
    this.liveAnalysis = null;

    if (move === PASS_MOVE) this.audio.playPass();
    else this.audio.playStone(captured);

    if (aiResult && aiResult.elapsedMs !== undefined) {
      const simTag = aiResult.sims > 0 ? ` · ${aiResult.sims} sims` : "";
      this.el.timingText.textContent = `${Math.round(aiResult.elapsedMs)} ms${simTag}`;
    }

    if (nextBoard.isOver()) {
      this._finishGameByScore(nextBoard);
    }

    this._refreshAllUI();

    if (!this.gameOver) {
      if (this.overlayMode === "policy" || this.overlayMode === "ownership") {
        this._requestPositionAnalysis(nextBoard, this.viewPly);
      } else if (this.mode === "human-vs-human") {
        // Keep evaluation bar alive in 2-player mode too
        this._requestPositionAnalysis(nextBoard, this.viewPly);
      }
    }
  }

  _applyHumanMove(move) {
    this._commitMove(move, null);
    if (!this.gameOver) {
      this._maybeTriggerAITurn();
    }
  }

  _finishGameByScore(board) {
    this._stopWatchAutoplay();
    this.gameOver = true;
    this.deadMask.fill(0);
    this._recomputeFinalResult(board);

    // Automatically show exact territory scoring on game completion and run AI dead-stone pre-detection
    this.overlayMode = "area";
    this._syncOverlayButtons();
    this._requestPositionAnalysis(board, this.snapshots.length - 1, false, true);
  }

  resignGame() {
    if (this.gameOver) return;
    this._stopWatchAutoplay();
    this.gameGeneration += 1;
    this.activeMoveReqId = null;
    this._setThinking(false);

    const b = this._liveBoard();
    this.gameOver = true;
    this.resignedBy = b.toPlay;
    this.resultText = b.toPlay === BLACK ? "W+Resign" : "B+Resign";
    this._refreshAllUI();
  }

  undoMove() {
    if (this.snapshots.length <= 1) return;
    this._stopWatchAutoplay();
    this.gameGeneration += 1;
    this.activeMoveReqId = null;
    this._setThinking(false);

    this.gameOver = false;
    this.resultText = "";
    this.resignedBy = 0;
    this.deadMask.fill(0);
    this.hintMove = -1;

    // In Human vs AI, step back until it's the human's turn again (typically 2 plies)
    if (this.mode === "human-vs-ai") {
      this.snapshots.pop();
      while (this.snapshots.length > 1 && !this._isHumanTurn(this._liveBoard())) {
        this.snapshots.pop();
      }
    } else {
      this.snapshots.pop();
    }

    this.viewPly = this.snapshots.length - 1;
    this.liveAnalysis = null;
    if (this.overlayMode === "area") {
      this.overlayMode = "none";
      this._syncOverlayButtons();
    }
    this._refreshAllUI();
    this._maybeTriggerAITurn();
  }

  branchFromViewedPly() {
    if (this._isViewingLive()) return;
    this._stopWatchAutoplay();
    this.gameGeneration += 1;
    this.activeMoveReqId = null;
    this._setThinking(false);

    this.snapshots = this.snapshots.slice(0, this.viewPly + 1);
    this.gameOver = false;
    this.resultText = "";
    this.resignedBy = 0;
    this.deadMask.fill(0);
    this.hintMove = -1;
    this.liveAnalysis = null;
    this._refreshAllUI();
    if (this.mode === "human-vs-ai") {
      this._maybeTriggerAITurn();
    }
  }

  goToPly(ply) {
    const clamped = Math.max(0, Math.min(this.snapshots.length - 1, ply));
    if (clamped === this.viewPly) return;
    this.viewPly = clamped;
    this.hintMove = -1;
    this.liveAnalysis = null;
    this._refreshAllUI();
    if (this.overlayMode === "policy" || this.overlayMode === "ownership") {
      this._requestPositionAnalysis(this._viewedBoard(), this.viewPly);
    }
  }

  _analyzerModel() {
    // Prefer the strongest active v4 neural net in the match, else #1 champion
    const candidates = [this.whiteChoice, this.blackChoice, DEFAULT_CHAMP_ID];
    for (const id of candidates) {
      const m = this.modelsById.get(id);
      if (m && m.supportsOwnership && m.dualHead) return m;
    }
    return this.modelsById.get(DEFAULT_CHAMP_ID) || this.manifest.models[0];
  }

  _serializeBoard(b) {
    return {
      grid: Array.from(b.grid),
      toPlay: b.toPlay,
      koPoint: b.koPoint,
      lastMove: b.lastMove,
      consecutivePasses: b.consecutivePasses,
      moveCount: b.moveCount,
      capturesBlack: b.capturesBlack,
      capturesWhite: b.capturesWhite,
      komi: b.komi,
      maxMoves: b.maxMoves,
    };
  }

  _maybeTriggerAITurn() {
    if (this.gameOver || !this._isViewingLive()) return;
    if (this.mode === "ai-vs-ai" && !this.watchRunning) return;
    const b = this._liveBoard();
    if (this._isHumanTurn(b)) return;
    this._requestAIMove();
  }

  _requestAIMove() {
    if (this.gameOver || this.activeMoveReqId !== null) return;
    const board = this._liveBoard();
    const cfg = this._buildWorkerPlayerCfg(board.toPlay);
    if (!cfg) return;

    // Optional varied 2-ply opening in Watch AI vs AI mode so spectators see fresh games
    if (this.mode === "ai-vs-ai" && this.variedOpening && board.moveCount < 2) {
      const openMv = pickBalancedOpeningMove(board);
      this._commitMove(openMv, {
        move: openMv,
        winProbBlack: 0.5,
        scoreEstBlack: null,
        policy: null,
        ownershipBlack: null,
        topCandidates: [],
        sims: 0,
        elapsedMs: 1,
      });
      this._scheduleNextWatchMove();
      return;
    }

    const reqId = ++this.reqSeq;
    const gen = this.gameGeneration;
    this.activeMoveReqId = { reqId, gen };
    const simLabel = cfg.mctsSims > 0 ? `MCTS 0/${cfg.mctsSims}` : "Thinking…";
    this._setThinking(true, simLabel);

    this.worker.postMessage({
      type: "move",
      reqId,
      boardState: this._serializeBoard(board),
      playerCfg: cfg,
    });
  }

  _requestPositionAnalysis(board, ply, isHint = false, detectDead = false) {
    const model = this._analyzerModel();
    if (!model) return;
    const reqId = ++this.reqSeq;
    const gen = this.gameGeneration;
    this.activeAnalysisReqId = { reqId, gen, ply, isHint, detectDead };
    if (isHint) this._setThinking(true, "Analyzing…");
    this.worker.postMessage({
      type: "analyze",
      reqId,
      boardState: this._serializeBoard(board),
      modelId: model.id,
      metaFile: model.metaFile,
      weightsFile: model.weightsFile,
      evalSymmetries: detectDead ? 8 : Math.min(4, this.evalSymmetries),
    });
  }

  requestHint() {
    if (this.gameOver) return;
    this._requestPositionAnalysis(this._viewedBoard(), this.viewPly, true);
  }

  setOverlay(mode) {
    this.overlayMode = mode;
    this._syncOverlayButtons();

    if ((mode === "policy" || mode === "ownership") && !this.liveAnalysis) {
      const snap = this.snapshots[this.viewPly];
      const hasData = mode === "policy" ? Boolean(snap.policy) : Boolean(snap.ownershipBlack);
      if (!hasData) {
        this._requestPositionAnalysis(this._viewedBoard(), this.viewPly);
      }
    }
    this._refreshAllUI();
  }

  _syncOverlayButtons() {
    for (const btn of this.el.overlaySwitcher.querySelectorAll("button[data-overlay]")) {
      btn.classList.toggle("active", btn.dataset.overlay === this.overlayMode);
    }
    const notes = {
      none: "Clean board",
      policy: "Top candidate move probabilities (%)",
      ownership: "KataGo 81-pt territory prediction",
      area: "Exact Tromp-Taylor enclosed area",
    };
    this.el.overlayNote.textContent = notes[this.overlayMode] || "";
  }

  toggleWatchAutoplay() {
    if (this.gameOver) {
      this.resetGame();
      this.watchRunning = true;
      this._updateWatchButtons();
      this._requestAIMove();
      return;
    }
    if (this.watchRunning) {
      this._stopWatchAutoplay();
    } else {
      this.viewPly = this.snapshots.length - 1;
      this.watchRunning = true;
      this._updateWatchButtons();
      this._requestAIMove();
    }
  }

  stepAIMove() {
    if (this.gameOver) return;
    this._stopWatchAutoplay();
    this.viewPly = this.snapshots.length - 1;
    this._requestAIMove();
  }

  _stopWatchAutoplay() {
    this.watchRunning = false;
    if (this.watchTimer !== null) {
      clearTimeout(this.watchTimer);
      this.watchTimer = null;
    }
    this._updateWatchButtons();
  }

  _scheduleNextWatchMove() {
    if (!this.watchRunning || this.gameOver || this.mode !== "ai-vs-ai") return;
    if (this.watchTimer !== null) clearTimeout(this.watchTimer);
    this.watchTimer = setTimeout(() => {
      this.watchTimer = null;
      if (this.watchRunning && !this.gameOver && this._isViewingLive()) {
        this._requestAIMove();
      }
    }, this.watchDelayMs);
  }

  _updateWatchButtons() {
    if (this.gameOver) {
      this.el.btnPlayPause.textContent = "Rematch";
    } else if (this.watchRunning) {
      this.el.btnPlayPause.textContent = "Pause";
    } else {
      this.el.btnPlayPause.textContent = this.snapshots.length > 1 ? "Resume" : "Start Match";
    }
    this.el.btnStep.disabled = this.gameOver || this.activeMoveReqId !== null;
  }

  _setThinking(active, label = "Thinking…") {
    this.el.thinkingPill.style.display = active ? "inline-flex" : "none";
    this.el.thinkingLabel.textContent = label;
    this._updateActionButtons();
  }

  _onWorkerMessage(msg) {
    if (msg.type === "progress") {
      if (this.activeMoveReqId && this.activeMoveReqId.reqId === msg.reqId) {
        this.el.thinkingLabel.textContent = `MCTS ${msg.done}/${msg.total}`;
      }
      return;
    }

    if (msg.type === "moveResult") {
      const pending = this.activeMoveReqId;
      if (!pending || pending.reqId !== msg.reqId) return;
      this.activeMoveReqId = null;
      this._setThinking(false);
      if (pending.gen !== this.gameGeneration || this.gameOver) return;

      this._commitMove(msg.result.move, msg.result);
      if (!this.gameOver && this.mode === "ai-vs-ai" && this.watchRunning) {
        this._scheduleNextWatchMove();
      }
      return;
    }

    if (msg.type === "analysisResult") {
      const pending = this.activeAnalysisReqId;
      if (!pending || pending.reqId !== msg.reqId) return;
      this.activeAnalysisReqId = null;
      if (pending.isHint) this._setThinking(false);
      if (pending.gen !== this.gameGeneration || pending.ply !== this.viewPly) return;

      const an = msg.analysis;
      this.liveAnalysis = an;
      const snap = this.snapshots[pending.ply];
      if (snap) {
        snap.winProbBlack = an.winProbBlack;
        snap.scoreEstBlack = an.scoreEstBlack;
        snap.policy = an.policy;
        snap.ownershipBlack = an.ownershipBlack;
        snap.topCandidates = an.topCandidates;
      }

      if (pending.detectDead && this.gameOver && !this.resignedBy && snap && an.ownershipBlack) {
        this.deadMask = snap.board.detectDeadFromOwnership(an.ownershipBlack, 0.35);
        this._recomputeFinalResult(snap.board);
      }

      if (pending.isHint && an.topCandidates && an.topCandidates.length > 0) {
        this.hintMove = an.topCandidates[0].move;
        const topPct = Math.round(an.topCandidates[0].prob * 100);
        const topName = moveToGtp(this.hintMove);
        if (this.overlayMode === "none") {
          this.overlayMode = "policy";
          this._syncOverlayButtons();
        }
        this.el.overlayNote.textContent = `Hint: ${topName} (${topPct}%)`;
      }
      this._refreshAllUI();
      return;
    }

    if (msg.type === "error") {
      console.error("Worker error:", msg.message);
      this.activeMoveReqId = null;
      this.activeAnalysisReqId = null;
      this._setThinking(false);
    }
  }

  downloadSgf() {
    const moves = this.snapshots.slice(1).map((s) => s.move);
    const sgf = exportSgf(moves, {
      komi: 5.5,
      blackName: this._playerNameFor(this.blackChoice, this.blackSims),
      whiteName: this._playerNameFor(this.whiteChoice, this.whiteSims),
      result: this.resultText,
    });
    const blob = new Blob([sgf], { type: "application/x-go-sgf" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `simplegoboard_${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.sgf`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  _updateActionButtons() {
    const canPlay = this._canHumanPlayNow();
    const canMark = this._canMarkDeadNow();
    this.el.btnPass.disabled = !canPlay;
    this.el.btnUndo.disabled = this.snapshots.length <= 1 || this.activeMoveReqId !== null;
    this.el.btnResign.disabled = this.gameOver;
    this.el.btnHint.disabled = this.gameOver || this.activeMoveReqId !== null;
    this.canvas.classList.toggle("readonly", !canPlay && !canMark);
    this._updateWatchButtons();
  }

  _refreshAllUI() {
    const snap = this.snapshots[this.viewPly];
    const board = snap.board;
    const isLive = this._isViewingLive();
    const activeDeadMask = this.gameOver && !this.resignedBy && isLive ? this.deadMask : null;

    // Status bar
    this.el.capturesText.textContent = `Caps B:${board.capturesBlack} W:${board.capturesWhite}`;
    if (this.gameOver && isLive) {
      const bWon = this.resultText.startsWith("B+");
      this.el.turnDot.className = `stone-dot ${bWon ? "black" : "white"}`;
      this.el.turnText.textContent = `Game Over · ${this.resultText}`;
    } else {
      const isBlack = board.toPlay === BLACK;
      const who = this._playerNameFor(
        isBlack ? this.blackChoice : this.whiteChoice,
        isBlack ? this.blackSims : this.whiteSims
      );
      const passPrefix =
        board.lastMove === PASS_MOVE ? `${isBlack ? "White" : "Black"} passed · ` : "";
      this.el.turnDot.className = `stone-dot ${isBlack ? "black" : "white"}`;
      this.el.turnText.textContent = `${passPrefix}${isBlack ? "Black" : "White"} (${who}) to play`;
    }

    // Banner (either review mode OR game over summary)
    if (!isLive) {
      this.el.boardBanner.className = "board-banner review";
      this.el.bannerText.textContent = `Reviewing move ${this.viewPly} of ${this.snapshots.length - 1}`;
      this.el.bannerActions.innerHTML = "";

      const liveBtn = document.createElement("button");
      liveBtn.className = "btn btn-sm";
      liveBtn.textContent = "Back to Live";
      liveBtn.onclick = () => this.goToPly(this.snapshots.length - 1);

      const branchBtn = document.createElement("button");
      branchBtn.className = "btn btn-sm btn-primary";
      branchBtn.textContent = "Play from Here";
      branchBtn.onclick = () => this.branchFromViewedPly();

      this.el.bannerActions.append(liveBtn, branchBtn);
    } else if (this.gameOver) {
      this.el.boardBanner.className = "board-banner gameover";
      const br = board.areaBreakdown(activeDeadMask);
      const detail = this.resignedBy
        ? `Result: ${this.resultText}`
        : `Final Score: ${this.resultText} (B ${br.blackArea} vs W ${(br.whiteArea + br.komi).toFixed(1)}) · Click any stone to toggle dead groups`;
      this.el.bannerText.textContent = detail;
      this.el.bannerActions.innerHTML = "";

      if (!this.resignedBy) {
        if (this._hasDeadStones()) {
          const clearBtn = document.createElement("button");
          clearBtn.className = "btn btn-sm";
          clearBtn.textContent = "Clear Dead";
          clearBtn.onclick = () => {
            this.deadMask.fill(0);
            this._recomputeFinalResult(board);
            this._refreshAllUI();
          };
          this.el.bannerActions.append(clearBtn);
        }
        const autoBtn = document.createElement("button");
        autoBtn.className = "btn btn-sm";
        autoBtn.textContent = "Auto-Detect";
        autoBtn.title = "Use v4 neural ownership head to detect dead groups";
        autoBtn.onclick = () => this._requestPositionAnalysis(board, this.viewPly, false, true);
        this.el.bannerActions.append(autoBtn);
      }

      const rematchBtn = document.createElement("button");
      rematchBtn.className = "btn btn-sm btn-primary";
      rematchBtn.textContent = "Rematch";
      rematchBtn.onclick = () => this.resetGame();

      this.el.bannerActions.append(rematchBtn);
    } else {
      this.el.boardBanner.className = "board-banner hidden";
    }

    // Win probability bar
    const wpB = Math.max(0.01, Math.min(0.99, snap.winProbBlack ?? 0.5));
    const bPct = Math.round(wpB * 100);
    this.el.winBlackPct.textContent = `B ${bPct}%`;
    this.el.winWhitePct.textContent = `${100 - bPct}% W`;
    this.el.winbarFill.style.width = `${bPct}%`;

    if (snap.scoreEstBlack !== null && snap.scoreEstBlack !== undefined) {
      const s = snap.scoreEstBlack;
      const leader = s >= 0 ? `B+${Math.abs(s).toFixed(1)}` : `W+${Math.abs(s).toFixed(1)}`;
      this.el.scoreEstText.textContent = `AI Est ${leader}`;
    } else {
      this.el.scoreEstText.textContent = "Tromp-Taylor · Komi 5.5";
    }

    // Top candidate pills
    const cands = (this.liveAnalysis && this.liveAnalysis.topCandidates) || snap.topCandidates || [];
    this.el.topCandidates.innerHTML = "";
    if (cands.length > 0 && (this.overlayMode === "policy" || this.mode === "ai-vs-ai" || this.hintMove >= 0)) {
      cands.slice(0, 5).forEach((c, idx) => {
        const pill = document.createElement("span");
        pill.className = idx === 0 ? "cand-pill best" : "cand-pill";
        const gtp = moveToGtp(c.move);
        pill.textContent = c.visits
          ? `${gtp} ${Math.round(c.prob * 100)}% (${c.visits}v)`
          : `${gtp} ${Math.round(c.prob * 100)}%`;
        this.el.topCandidates.appendChild(pill);
      });
    }

    // Exact area score breakdown panel
    if (this.overlayMode === "area" || this.gameOver) {
      const br = board.areaBreakdown(activeDeadMask);
      const lead = br.score >= 0 ? `B+${br.score.toFixed(1)}` : `W+${Math.abs(br.score).toFixed(1)}`;
      const deadLine =
        br.deadBlack + br.deadWhite > 0
          ? `<div><strong>Dead stones removed:</strong> B:${br.deadBlack} · W:${br.deadWhite}</div>`
          : this._canMarkDeadNow()
          ? `<div style="color:var(--ink-muted)">Tip: click any dead stone group on the board to adjust score.</div>`
          : "";
      this.el.scoreBreakdown.classList.remove("hidden");
      this.el.scoreBreakdown.innerHTML = `
        <div><strong>Black:</strong> ${br.blackStones} stones + ${br.blackTerr} territory = <strong>${br.blackArea}</strong></div>
        <div><strong>White:</strong> ${br.whiteStones} stones + ${br.whiteTerr} territory + ${br.komi} komi = <strong>${(br.whiteArea + br.komi).toFixed(1)}</strong></div>
        <div><strong>Area Margin:</strong> ${lead}${br.dame > 0 ? ` (${br.dame} dame)` : ""}</div>
        ${deadLine}
      `;
    } else {
      this.el.scoreBreakdown.classList.add("hidden");
    }

    this._renderWinrateChart();
    this._renderMoveList();
    this._updatePlayerCards();
    this._updateActionButtons();
    this._renderBoard();
  }

  _renderBoard() {
    const snap = this.snapshots[this.viewPly];
    if (!snap) return;
    const isLive = this._isViewingLive();
    const activeDeadMask = this.gameOver && !this.resignedBy && isLive ? this.deadMask : null;
    const policy = (this.liveAnalysis && this.liveAnalysis.policy) || snap.policy;
    const ownershipBlack =
      (this.liveAnalysis && this.liveAnalysis.ownershipBlack) || snap.ownershipBlack;
    const exactArea = this.overlayMode === "area" ? snap.board.areaBreakdown(activeDeadMask) : null;

    this.renderer.render({
      board: snap.board,
      canHumanPlay: this._canHumanPlayNow(),
      canMarkDead: this._canMarkDeadNow(),
      deadMask: activeDeadMask,
      showMoveNumbers: this.showMoveNumbers,
      moveNumberMap: snap.moveNumberMap,
      overlayMode: this.overlayMode,
      policy,
      ownershipBlack,
      exactArea,
      hintMove: this.hintMove,
    });
  }

  _renderWinrateChart() {
    const svg = this.el.winrateSvg;
    const W = 320;
    const H = 68;
    const padX = 6;
    const padY = 6;
    const n = this.snapshots.length;

    const toX = (i) => (n <= 1 ? padX : padX + (i / (n - 1)) * (W - 2 * padX));
    const toY = (p) => padY + (1 - Math.max(0.02, Math.min(0.98, p))) * (H - 2 * padY);

    let pts = "";
    for (let i = 0; i < n; i++) {
      pts += `${toX(i).toFixed(1)},${toY(this.snapshots[i].winProbBlack ?? 0.5).toFixed(1)} `;
    }

    const curX = toX(this.viewPly);
    const curY = toY(this.snapshots[this.viewPly].winProbBlack ?? 0.5);
    const midY = H / 2;

    svg.innerHTML = `
      <line x1="${padX}" y1="${midY}" x2="${W - padX}" y2="${midY}" stroke="#cfc2ac" stroke-dasharray="3 3" stroke-width="1" />
      ${
        n > 1
          ? `<polyline fill="none" stroke="#286655" stroke-width="2" stroke-linejoin="round" points="${pts.trim()}" />`
          : ""
      }
      <line x1="${curX.toFixed(1)}" y1="${padY}" x2="${curX.toFixed(1)}" y2="${H - padY}" stroke="rgba(191,68,53,0.45)" stroke-width="1" />
      <circle cx="${curX.toFixed(1)}" cy="${curY.toFixed(1)}" r="3.6" fill="#bf4435" stroke="#fdfbf7" stroke-width="1.3" />
    `;

    svg.onclick = (e) => {
      if (n <= 1) return;
      const rect = svg.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
      this.goToPly(Math.round(frac * (n - 1)));
    };
  }

  _renderMoveList() {
    const total = this.snapshots.length - 1;
    this.el.plyCounter.textContent = `Move ${this.viewPly} / ${total}`;
    this.el.navFirst.disabled = this.viewPly <= 0;
    this.el.navPrev.disabled = this.viewPly <= 0;
    this.el.navNext.disabled = this.viewPly >= total;
    this.el.navLast.disabled = this.viewPly >= total;

    const list = this.el.moveList;
    if (total === 0) {
      list.innerHTML = '<div class="move-empty">No moves played yet.</div>';
      return;
    }

    list.innerHTML = "";
    for (let ply = 1; ply <= total; ply++) {
      const s = this.snapshots[ply];
      const chip = document.createElement("div");
      chip.className = ply === this.viewPly ? "move-chip active" : "move-chip";
      const coord = moveToGtp(s.move);
      const bPct = Math.round((s.winProbBlack ?? 0.5) * 100);
      chip.innerHTML = `
        <span class="move-chip-left">
          <span class="stone-dot ${s.color === BLACK ? "black" : "white"}" style="width:10px;height:10px"></span>
          <span>${ply}. ${coord}</span>
        </span>
        <span style="opacity:0.7;font-size:0.7rem">${bPct}%</span>
      `;
      chip.onclick = () => this.goToPly(ply);
      list.appendChild(chip);
    }

    const activeChip = list.querySelector(".move-chip.active");
    if (activeChip) {
      activeChip.scrollIntoView({ block: "nearest" });
    }
  }
}

const app = new SimpleGoApp();
app.init().catch((err) => {
  console.error("SimpleGoBoard initialization error:", err);
  const turnText = document.getElementById("turn-text");
  if (turnText) turnText.textContent = `Error: ${err.message}`;
});
