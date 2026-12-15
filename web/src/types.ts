export type Status = "uploaded" | "queued" | "processing" | "done" | "failed";

export type MatchRow = {
  id: number;
  title: string;
  teams: [string, string];
  status: Status;
  stage: string | null;
  progress: number;
  error: string | null;
  kind: "video" | "demo";
  has_video: boolean;
  calibrated: boolean;
  half_time_s: number | null;
  summary: {
    headline: string | null;
    writer: string;
    minutes: number;
    possession: [number | null, number | null];
    formations: [string | null, string | null];
    insights: number;
    events: number;
  } | null;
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

export type Segment = {
  seconds: number; minutes: number;
  teams: Record<TeamKey, TeamStats>;
  passes: Pass[];
  networks?: Record<TeamKey, Network>;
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
  pitch_m: [number, number];
  report: {
    headline: string; summary: string; halves?: string;
    teams: { team: number; strengths: string[]; weaknesses: string[]; advice: string[] }[];
    key_moments: string[]; writer: string; llm_error?: string;
  };
};
