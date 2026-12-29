import type { Analysis, Clip, CodeButton, VideoTracks, ClipsResponse, Drawing, DrawShape, Playlist, PlaylistItem, ScoutReport, ScoutTeam, Competition, CompetitionDetail, FbTeam, FootballDataStatus, MatchRow, PlayerProfile, StatsSources, StatSummary, TeamDetail, TeamProfile } from "./types";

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

const send = <T,>(path: string, method: string, body: unknown) =>
  fetch(BASE + path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }).then(json<T>);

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
  sound: (id: number) => fetch(`${BASE}/api/matches/${id}/sound`).then(json<{ sound: boolean | null }>),
  stop: (id: number) => fetch(`${BASE}/api/matches/${id}/stop`, { method: "POST" }).then(json<MatchRow>),
  analysis: (id: number) => fetch(`${BASE}/api/matches/${id}/analysis`).then(json<Analysis>),
  health: () => fetch(BASE + "/api/health", { cache: "no-store" }).then(json<{ ok: boolean; auto_pitch?: boolean }>),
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
  reanalyse: (id: number) => fetch(`${BASE}/api/matches/${id}/reanalyse`, { method: "POST" }).then(json<MatchRow>),
  clips: (id: number) => fetch(`${BASE}/api/matches/${id}/clips`).then(json<ClipsResponse>),
  saveNote: (id: number, clipId: string, body: { tags?: string[]; comment?: string }) =>
    send<{ id: string; tags: string[]; comment: string }>(`/api/matches/${id}/clips/${encodeURIComponent(clipId)}`, "PUT", body),
  addClip: (id: number, body: { start: number; end: number; label: string; team?: number | null; tags?: string[]; code?: string; player?: number | null }) =>
    send<Clip>(`/api/matches/${id}/clips`, "POST", body),
  editClip: (id: number, clipId: string, body: Partial<{ start: number; end: number; label: string; team: number | null; player: number | null; code: string; tags: string[]; comment: string }>) =>
    send<Clip>(`/api/matches/${id}/clips/${encodeURIComponent(clipId)}`, "PATCH", body),
  eventsCsv: (id: number) => `${BASE}/api/matches/${id}/events.csv`,
  codeWindow: () => fetch(BASE + "/api/code-window").then(json<{ buttons: CodeButton[] }>),
  saveCodeWindow: (buttons: CodeButton[]) => send<{ buttons: CodeButton[] }>("/api/code-window", "PUT", { buttons }),
  videoTracks: (id: number) => fetch(`${BASE}/api/matches/${id}/video-tracks`).then(json<VideoTracks>),
  deleteClip: (id: number, clipId: string) => fetch(`${BASE}/api/matches/${id}/clips/${encodeURIComponent(clipId)}`, { method: "DELETE" }),
  playlists: () => fetch(BASE + "/api/playlists").then(json<Playlist[]>),
  playlist: (pid: number) => fetch(`${BASE}/api/playlists/${pid}`).then(json<Playlist>),
  createPlaylist: (name: string, items: PlaylistItem[] = []) => send<Playlist>("/api/playlists", "POST", { name, items }),
  editPlaylist: (pid: number, body: { name?: string; items?: PlaylistItem[] }) => send<Playlist>(`/api/playlists/${pid}`, "PATCH", body),
  deletePlaylist: (pid: number) => fetch(`${BASE}/api/playlists/${pid}`, { method: "DELETE" }),
  exportPlaylist: (pid: number) => send<{ state: string }>(`/api/playlists/${pid}/export`, "POST", {}),
  playlistVideo: (pid: number) => `${BASE}/api/playlists/${pid}/export.mp4`,
  playlistCsv: (pid: number) => `${BASE}/api/playlists/${pid}/export.csv`,
  drawings: (id: number) => fetch(`${BASE}/api/matches/${id}/drawings`).then(json<Drawing[]>),
  addDrawing: (id: number, body: { t: number; title: string; shapes: DrawShape[]; clip_id?: string | null; hold_s?: number | null }) =>
    send<Drawing>(`/api/matches/${id}/drawings`, "POST", body),
  editDrawing: (id: number, did: number, body: { title?: string; shapes?: DrawShape[] }) => send<Drawing>(`/api/matches/${id}/drawings/${did}`, "PATCH", body),
  deleteDrawing: (id: number, did: number) => fetch(`${BASE}/api/matches/${id}/drawings/${did}`, { method: "DELETE" }),
  drawingPng: (id: number, did: number) => `${BASE}/api/matches/${id}/drawings/${did}.png`,
  scoutTeams: () => fetch(BASE + "/api/scouting/teams").then(json<ScoutTeam[]>),
  scoutReport: (picks: string, name: string) => fetch(`${BASE}/api/scouting/report?matches=${encodeURIComponent(picks)}&name=${encodeURIComponent(name)}`).then(json<ScoutReport>),
  scoutPdf: (picks: string, name: string) => `${BASE}/api/scouting/report.pdf?matches=${encodeURIComponent(picks)}&name=${encodeURIComponent(name)}`,
  statsImport: (form: FormData) =>
    fetch(BASE + "/api/stats/import", { method: "POST", body: form }).then(json<{ saved: { file: string; rows: number }[]; errors: string[] }>),
};
