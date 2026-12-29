export type Status = "uploaded" | "queued" | "processing" | "done" | "failed";

export type MatchRow = {
  id: number;
  title: string;
  teams: [string, string];
  status: Status;
  stage: string | null;
  progress: number;
  error: string | null;
  kind: string;
  has_video: boolean;
  calibrated: boolean;
  half_time_s: number | null;
  score: { start: [number, number]; goals: [number, number][] } | null;
  summary: {
    headline: string | null;
    writer: string;
    minutes: number;
    possession: [number | null, number | null];
    formations: [string | null, string | null];
    insights: number;
    events: number;
    players_tracked?: number;
    distance_km?: [number, number];
    pass_accuracy?: [number | null, number | null];
    processing_s?: number;
    coach_tools?: number;
    clips?: number;
  } | null;
  job?: string | null;
  created_at: string | null;
};

export type TeamKey = "0" | "1";

export type Shape = {
  length_m: number; width_m: number; area_m2: number;
  line_height_m: number; gap_def_mid_m: number | null; gap_mid_att_m: number | null;
};

export type Passing = {
  attempts: number; completed: number; completion_pct: number | null;
  progressive: number; avg_length_m: number | null; intercepted: number; duels_lost: number;
};

export type TeamStats = {
  formation: string | null;
  formation_share: number | null;
  formation_method?: string;
  distance_m: number;
  m_per_min: number | null;
  hsr_m: number;
  sprints: number;
  top_speed_kmh: number | null;
  possession_pct?: number | null;
  pitch_control_pct?: number;
  passing?: Passing;
  shape?: { frames: number; all?: Shape; in_possession?: Shape; out_of_possession?: Shape };
};

export type NetNode = {
  id: number; x: number; y: number; touches: number;
  passes_made: number; passes_received: number; share_of_passes: number;
};
export type NetEdge = { a: number; b: number; passes: number };
export type Network = { team: number; nodes: NetNode[]; edges: NetEdge[]; passes: number; passes_left_out: number };

export type Pass = {
  frame: number; end_frame: number; team: number; from_id: number; to_id: number | null;
  complete: boolean; x0: number; y0: number; x1: number; y1: number;
  length_m: number; progressive: boolean; kind: string;
};

export type Hull = { all: number | null; in_possession: number | null; out_of_possession: number | null };

export type ActionTeam = {
  players_per_possession: { possessions: number; mean: number | null; median: number | null; max: number | null; distribution: Record<string, number> };
  dangerous_possessions: { count: number; share_pct: number | null; shots: number; shots_on_goal_unblocked: number; blocked: number; goals: number; own_goals_for: number };
  convex_hull_m2: Hull & { samples: number; by_state: Partial<Record<"winning" | "drawing" | "losing", Hull>> };
  high_intensity: {
    count: number; distance_m: number; avg_m: number | null;
    with_ball: { count: number; distance_m: number }; without_ball: { count: number; distance_m: number };
    top_players: { track_id: number; count: number; distance_m: number }[];
  };
  rivals_overtaken: { forward_passes: number; total: number; per_forward_pass: number | null; passes_overtaking: number; nearest_opponent_m: number | null };
  drives_past_line: { count: number; from_defensive_third: number; opponents_passed: number };
  high_impact: { count: number };
  distance_after_loss: { losses: number; team_m_per_loss: number | null; player_m_per_loss: number | null;
    top_players: { track_id: number; losses: number; m_per_loss: number }[] };
  recoveries: { count: number; advantageous: number; share_pct: number | null };
};

export type Shot = { t: number; frame: number; team: number; track_id: number | null; x: number; y: number; outcome: "goal" | "saved" | "blocked" | "wide"; on_goal_unblocked: boolean };
export type Drive = { t: number; team: number; track_id: number; x0: number; y0: number; x1: number; y1: number;
  opponents_passed: number; defenders_passed: number; from_defensive_third: boolean; avg_speed_kmh: number; peak_speed_kmh: number };
export type Recovery = { t: number; team: number; track_id: number; x: number; y: number; opponents_ahead: number; team_mates_ahead: number; advantageous: boolean };
export type HighImpact = { t: number; team: number; track_id: number; carry_m: number; carry_s: number; shot_t: number; shot_outcome: string };

export type Actions = {
  ball_in_play_pct: number | null;
  score: { start: [number, number]; end: [number, number]; goals_from: "given" | "detected" };
  goals: { t: number; team: number; own_goal: boolean }[];
  shots: Shot[];
  possessions: { t: number; team: number; seconds: number; players: number; dangerous: boolean; start_reason: string; end_reason: string }[];
  teams: Record<TeamKey, ActionTeam>;
  drives: Drive[];
  high_impact: HighImpact[];
  recoveries: Recovery[];
};

export type PlayerRun = {
  track_id: number; team: number; seconds: number; distance_m: number; m_per_min: number;
  hsr_m: number; sprint_m: number; sprints: number; top_speed_kmh: number;
};

export type Formation = { team: number; window: number; start_s: number; formation: string; players: number };

export type Segment = {
  seconds: number; minutes: number;
  physical?: PlayerRun[];
  formations?: Formation[];
  teams: Record<TeamKey, TeamStats>;
  passes: Pass[];
  networks?: Record<TeamKey, Network>;
  actions?: Actions;
  pressing?: Pressing;
  buildup?: Buildup;
  players?: PlayerPerf[];
};

export type Evidence = { measure: string; value: number | string; unit: string; context: string };
export type Insight = {
  team: number; kind: "weakness" | "strength" | "change";
  title: string; detail: string; evidence: Evidence[]; severity: number;
};

export type MatchEvent = {
  t: number; frame: number; team: number; type: string; where: string;
  x: number; y: number; importance: number; text: string; clock: string;
};

export type Analysis = {
  numbers?: { numbers: Record<string, number>; spans?: Record<string, [number, number]>; reused?: number[] };
  source: { detector: string | null; frames: number; fps: number; ball_seen_pct: number | null; note: string | null;
    calibration: { mean_reprojection_error_m?: number | null } | null };
  teams: Record<TeamKey, { name: string; kit: string | null; attacks: string }>;
  half_time: { split_frame: number | null; split_s: number | null };
  match: Segment;
  halves: Segment[];
  comparison: { measure: string; team: number; first: number | string | null; second: number | string | null; change: number | null }[];
  events: MatchEvent[];
  insights: Insight[];
  heatmaps: Record<TeamKey, number[][]>;
  average_positions: Record<TeamKey, { id: number; x: number; y: number; frames: number }[]>;
  replay: { fps: number; frames: (number | null)[][]; teams: { home: { players: unknown[] }; away: { players: unknown[] } } };
  live?: Live;
  pitch_m: [number, number];
  report: {
    headline: string; summary: string; halves?: string;
    teams: { team: number; strengths: string[]; weaknesses: string[]; advice: string[] }[];
    key_moments: string[]; writer: string; llm_error?: string;
  };
};

export type LiveEntry = {
  frame: number;
  t: number;
  clock: string;
  team: number | null;
  kind: string;
  text: string;
  length_m?: number | null;
  overtaken?: number;
  distance_m?: number;
  team_m?: number;
  players?: number;
  dangerous?: boolean;
  advantageous?: boolean;
  /** "model" when the tracking-based action model spotted it */
  source?: string;
};

/** The synced match view: positions as the camera sees them, a few times a second. */
export type Live = {
  video_fps: number;
  first_frame: number;
  step: number;
  fps: number;
  seconds: number;
  tracks: { id: number; team: number; keeper?: boolean }[];
  /** which way each team attacks in this clip, as the camera sees it */
  attack_right?: Record<string, boolean>;
  /** [ball x, ball y, then (track index, x, y) for each player in view] */
  frames: (number | null)[][];
  log: LiveEntry[];
  /** [frame, team, convex hull area of the outfield players in m²], twice a second */
  hull?: [number, number, number][];
  /** camera shots of the whole video, frames from 1: only "wide" ones are mapped and counted */
  shots?: { start: number; end: number; kind: "wide" | "close" | "other" | "replay" }[];
};

// ---------------------------------------------------------------- player and team stats
export type Credit = { source: string; name: string; url: string; terms: string };

export type StatRow = {
  source: string;
  competition: string;
  season: string;
  team: string;
  name: string;
  position?: string;
  country?: string;
  stats: Record<string, number>;
  extra?: Record<string, Record<string, number>>;
  info?: Record<string, string | number>;
  matches?: Game[];
};

export type Game = {
  date: string | null; status: string; matchday: number | null; stage: string | null;
  home: string; away: string; home_goals: number | null; away_goals: number | null;
};

export type StatSummary = {
  id: string;
  name: string;
  seasons: number;
  sources: string[];
  competitions: string[];
  teams?: string[];
  position?: string;
  country?: string;
  matches?: number;
  minutes?: number;
  goals?: number;
  assists?: number;
  wins?: number;
  draws?: number;
  losses?: number;
  goals_for?: number;
  goals_against?: number;
};

export type PlayerProfile = StatSummary & { rows: StatRow[]; credits: Credit[] };

export type SquadRow = {
  id: string; name: string; position: string; source: string; competition: string; season: string;
  matches: number | null; minutes: number | null; goals: number | null; assists: number | null; xg: number | null;
};

export type TeamProfile = StatSummary & { rows: StatRow[]; squad: SquadRow[]; credits: Credit[]; info: Record<string, string | number> };

export type FootballDataStatus = {
  configured: boolean;
  token_env: string;
  syncing: boolean;
  error: string | null;
  fetched_at: string | null;
  competitions: { code: string; name: string; season: string; teams: number; matches: number; not_in_plan: string[] }[];
  coverage: string;
  credit: Credit;
};

export type StatsSources = {
  sources: Credit[];
  competitions: { competition: string; season: string; source: string; players: number; teams: number }[];
  imports: { file: string; entity?: string; rows?: number; error?: string }[];
  football_data: FootballDataStatus;
  players: number;
  teams: number;
};

// ---------------------------------------------------------------- football-data.org views
export type FbTeam = { id: number | null; name: string; short: string; tla: string; crest: string };

export type FbMatch = {
  id: number | null; date: string | null; status: string; matchday: number | null; stage: string; group: string;
  home: FbTeam; away: FbTeam; score: [number | null, number | null]; half_time: [number | null, number | null];
  winner: string | null; result?: string; competition?: { code: string; name: string; emblem: string };
};

export type Competition = {
  code: string; name: string; emblem: string; type: string; area: string; season: string; matchday: number | null;
  teams: number; live: number;
};

export type TableRow = {
  position: number; team: FbTeam; played: number; won: number; draw: number; lost: number; points: number;
  goals_for: number; goals_against: number; goal_difference: number | null; form: string[];
};

export type CompetitionDetail = Omit<Competition, "teams" | "live"> & {
  tables: { group: string; stage: string; rows: TableRow[] }[];
  rounds: { name: string; matches: FbMatch[] }[];
  current_round: string | null;
  not_in_plan: string[];
};

export type Standing = { competition: Omit<Competition, "teams" | "live">; group: string; row: TableRow; nearby: TableRow[] };

export type TeamDetail = FbTeam & {
  info: Record<string, string | number>;
  competitions: Omit<Competition, "teams" | "live">[];
  league: Standing | null;
  standings: Standing[];
  form: string[];
  next: FbMatch | null;
  live: FbMatch[];
  results: FbMatch[];
  fixtures: FbMatch[];
  squad: { name: string; position: string; nationality: string; date_of_birth: string }[];
};

// ---------------------------------------------------------------- coach tools

export type Clip = {
  id: string;
  type: string;
  label: string;
  group: string;
  team: number | null;
  frame: number | null;
  t: number | null;
  start: number;
  end: number;
  text: string;
  x: number | null;
  y: number | null;
  half: "own" | "opponent" | null;
  third: "defensive" | "middle" | "final" | null;
  players: number[];
  tags: string[];
  comment: string;
  lane?: string;
  outcome?: string;
  code?: string | null;
  player?: number | null;
  advantageous?: boolean;
  regained_s?: number | null;
};
export type ClipType = { type: string; label: string; group: string; count: number };
export type ClipsResponse = { clips: Clip[]; types: ClipType[]; groups: string[]; tags: string[]; complete: boolean };

export type PlaylistItem = { match_id: number; clip_id: string; start: number; end: number; label: string; note: string; match_title?: string };
export type ExportState = { state: "none" | "working" | "ready" | "stale" | "failed"; progress?: number; error?: string; size_mb?: number };
export type Playlist = { id: number; name: string; items: PlaylistItem[]; seconds: number; export: ExportState; updated_at: string | null };

export type ShapeKind = "arrow" | "line" | "rect" | "ellipse" | "poly" | "highlight" | "pen" | "text" | "label";
export type DrawShape = { kind: ShapeKind; points: [number, number][]; color: string; text?: string; dashed?: boolean; r?: number; spot?: boolean; track?: number; speed?: boolean };
export type Drawing = { id: number; match_id: number; t: number; title: string; shapes: DrawShape[]; clip_id: string | null; hold_s: number | null };

export type VideoTracks = {
  video_fps: number; fps: number; width: number; height: number;
  tracks: { id: number; n?: number | null; team: number; role: string }[];
  frames: (number | null)[][];
  speed: { shown: boolean; why: string | null; calibration_error_m: number | null; rule: string };
};
export type CodeButton = { code: string; key: string; before: number; after: number; mode: "instant" | "span"; color: string };
export type PlayerPerf = {
  track_id: number; team: number; keeper: boolean; minutes: number; distance_m: number; m_per_min: number | null; hsr_m: number; sprint_m: number;
  sprints: number; top_speed_kmh: number | null; top_speed_reliable: boolean; touches: number; passes: number; passes_completed: number;
  pass_pct: number | null; progressive_passes: number; avg_pass_m: number | null; received: number; ball_losses: number; interceptions: number;
  duels_won: number; recoveries: number; recoveries_advantageous: number; high_intensity_runs: number; drives: number; shots: number;
};

export type BlockDraw = { back_x: number; mid_x: number | null; front_x: number; y0: number; y1: number };
export type PressTeam = {
  block?: {
    samples: number; style: "high" | "mid" | "low"; style_share_pct: Record<"high" | "mid" | "low", number | null>;
    line_height_m: number | null; midfield_m: number | null; front_m: number | null; length_m: number | null; width_m: number | null;
    gap_def_mid_m: number | null; gap_mid_att_m: number | null; draw: BlockDraw;
    by_ball_zone: Record<string, { samples: number; line_height_m: number | null; length_m: number | null }>;
  };
  pressure?: { samples: number; pressed_pct: number | null; nearest_m: number | null; near_10m: number; by_zone_pct: Record<string, number | null> };
  ppda?: { passes: number; defensive_actions: number; value: number | null };
  regains?: { losses: number; within_5s: number; within_10s: number; pct_5s: number | null; pct_10s: number | null; median_s: number | null; lost_in_own_half: number };
  press_broken?: { pressed_possessions: number; broken: number; broken_pct: number | null; by_lane: Record<string, number>; by_how: Record<string, number> };
};
export type Loss = { t: number; frame: number; team: number; x: number; y: number; half: string; third: string; regained_s: number | null; regain_x: number | null; regain_y: number | null };
export type PressBreak = { t: number; frame: number; team: number; against: number; how: string; x0: number; y0: number; x1: number; y1: number; lane: string; seconds: number };
export type Pressing = { teams: Record<TeamKey, PressTeam>; losses: Loss[]; breaks: PressBreak[] };

export type PhaseKey = "build_up" | "progression" | "final_third";
export type BuildTeam = {
  passes_by_phase: Record<PhaseKey, { attempts: number; completed: number; completion_pct: number | null; forward_pct: number | null; long_pct: number | null }>;
  networks: Record<PhaseKey, Network>;
  progression: { forward_m_by_pass: number; forward_m_by_carry: number; carry_share_pct: number | null; progressive_passes: number; progressive_carries: number };
  final_third_entries: { count: number; by_lane: Record<string, number>; by_how: Record<string, number> };
  box_entries: { count: number; by_lane: Record<string, number>; by_how: Record<string, number> };
  build_ups: { count: number; reached_pct: Record<"middle_third" | "final_third" | "box" | "shot", number | null>; long_start_pct: number | null; median_s_to_final_third: number | null };
};
export type Entry = { t: number; frame: number; team: number; kind: "final_third" | "box"; how: string; x: number; y: number; x0: number | null; y0: number | null; lane: string };
export type BuildUp = { t: number; frame: number; team: number; outcome: string; start: string; furthest_m: number };
export type Buildup = { teams: Record<TeamKey, BuildTeam>; entries: Entry[]; build_ups: BuildUp[]; carries: unknown[] };

export type ScoutTeam = { name: string; matches: { match_id: number; title: string; team: 0 | 1; opponent: string; date: string | null; coach_tools: boolean }[] };
export type ScoutMeasure = { key: string; label: string; unit: string; digits: number; value: number | null };
export type ScoutReport = {
  team: string;
  n_matches: number;
  minutes: number;
  matches: { match_id: number; title: string; opponent: string; minutes: number; formation: string | null; score?: string; values: Record<string, number | null> }[];
  measures: ScoutMeasure[];
  formations: { formation: string; matches: number }[];
  lanes: Record<string, Record<"left" | "centre" | "right", number>>;
  totals: Record<string, number>;
  points: {
    losses: { x: number; y: number; regained: boolean; match_id: number }[];
    regains: { x: number; y: number; advantageous: boolean }[];
    breaks_against: { x0: number; y0: number; x1: number; y1: number }[];
    entries: { x: number; y: number; kind: string; lane: string }[];
    shots: { x: number; y: number; outcome: string }[];
  };
  habits: { area: string; text: string; evidence: string }[];
  advice: string[];
  sample_note: string;
  missing: number[];
  needs_update: number[];
};
