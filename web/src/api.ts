import type { Analysis, Competition, CompetitionDetail, FbTeam, FootballDataStatus, MatchRow, PlayerProfile, StatsSources, StatSummary, TeamDetail, TeamProfile } from "./types";

// Where the API lives. Empty when the dashboard is served by the API itself (the Space, or
// `tactiq serve`); the Space's address when the dashboard is hosted elsewhere, such as Vercel.
export const BASE = (import.meta.env.VITE_API_URL ?? "").replace(/\/+$/, "");

const json = async <T,>(r: Response): Promise<T> => {
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `${r.status} ${r.statusText}`);
  }
  return r.json() as Promise<T>;
};

export const api = {
  list: () => fetch(BASE + "/api/matches").then(json<MatchRow[]>),
  get: (id: number) => fetch(`${BASE}/api/matches/${id}`).then(json<MatchRow>),
  upload: (form: FormData) => fetch(BASE + "/api/matches", { method: "POST", body: form }).then(json<MatchRow>),
  /** Upload with progress (0 to 1); the server starts the analysis when the file is in. */
  uploadVideo: (file: File, onProgress: (f: number) => void) =>
    new Promise<MatchRow>((resolve, reject) => {
      const form = new FormData();
      form.append("video", file);
      const xhr = new XMLHttpRequest();
      xhr.open("POST", BASE + "/api/matches");
      xhr.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(e.loaded / e.total); };
      xhr.onload = () => {
        let body: { detail?: unknown } & Partial<MatchRow> = {};
        try { body = JSON.parse(xhr.responseText); } catch { /* not JSON */ }
        if (xhr.status >= 200 && xhr.status < 300) { onProgress(1); resolve(body as MatchRow); }
        else reject(new Error(typeof body.detail === "string" ? body.detail : `Upload failed (${xhr.status})`));
      };
      xhr.onerror = () => reject(new Error("The upload stopped: check your connection and try again."));
      xhr.send(form);
    }),
  rename: (id: number, body: { title?: string; team0?: string; team1?: string }) =>
    fetch(`${BASE}/api/matches/${id}`, { method: "PATCH", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then(json<MatchRow>),
  remove: (id: number) => fetch(`${BASE}/api/matches/${id}`, { method: "DELETE" }),
  process: (id: number) => fetch(`${BASE}/api/matches/${id}/process`, { method: "POST" }).then(json<MatchRow>),
  analysis: (id: number) => fetch(`${BASE}/api/matches/${id}/analysis`).then(json<Analysis>),
  landmarks: () => fetch(BASE + "/api/landmarks").then(json<{ landmarks: Record<string, [number, number]>; auto_pitch?: boolean }>),
  health: () => fetch(BASE + "/api/health", { cache: "no-store" }).then(json<{ ok: boolean; auto_pitch?: boolean }>),
  calibrate: (id: number, body: { image_size: [number, number]; points: Record<string, [number, number]> }) =>
    fetch(`${BASE}/api/matches/${id}/calibration`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then(json<{ mean_error_m: number; outliers: string[]; hint: string; points: number }>),
  file: (id: number, name: string) => `${BASE}/api/matches/${id}/files/${name}`,
  frame: (id: number) => `${BASE}/api/matches/${id}/frame.jpg`,
  detect: (id: number, t: number) => `${BASE}/api/matches/${id}/detect.jpg?t=${t}`,
  pitch: (id: number, t: number) => `${BASE}/api/matches/${id}/pitch.jpg?t=${t}`,
  footballCompetitions: () => fetch(BASE + "/api/football/competitions").then(json<{ competitions: Competition[]; status: FootballDataStatus }>),
  footballCompetition: (code: string) => fetch(`${BASE}/api/football/competitions/${encodeURIComponent(code)}`).then(json<CompetitionDetail>),
  footballTeam: (id: number) => fetch(`${BASE}/api/football/teams/${id}`).then(json<TeamDetail>),
  footballSearch: (q: string) =>
    fetch(`${BASE}/api/football/search?q=${encodeURIComponent(q)}`).then(json<{ teams: (FbTeam & { competition: { code: string; name: string; emblem: string } })[]; competitions: Competition[] }>),
  statsSources: () => fetch(BASE + "/api/stats/sources").then(json<StatsSources>),
  statsSearch: (q: string, kind: "players" | "teams") =>
    fetch(`${BASE}/api/stats/search?kind=${kind}&q=${encodeURIComponent(q)}`).then(json<StatSummary[]>),
  statsPlayer: (id: string) => fetch(`${BASE}/api/stats/players/${encodeURIComponent(id)}`).then(json<PlayerProfile>),
  statsTeam: (id: string) => fetch(`${BASE}/api/stats/teams/${encodeURIComponent(id)}`).then(json<TeamProfile>),
  statsImport: (form: FormData) =>
    fetch(BASE + "/api/stats/import", { method: "POST", body: form }).then(json<{ saved: { file: string; rows: number }[]; errors: string[] }>),
};
