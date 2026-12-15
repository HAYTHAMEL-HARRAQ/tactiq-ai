import type { Analysis, MatchRow } from "./types";

const json = async <T,>(r: Response): Promise<T> => {
  if (!r.ok) {
    const body = await r.json().catch(() => ({}));
    throw new Error(typeof body.detail === "string" ? body.detail : `${r.status} ${r.statusText}`);
  }
  return r.json() as Promise<T>;
};

export const api = {
  list: () => fetch("/api/matches").then(json<MatchRow[]>),
  get: (id: number) => fetch(`/api/matches/${id}`).then(json<MatchRow>),
  demo: () => fetch("/api/demo", { method: "POST" }).then(json<MatchRow>),
  upload: (form: FormData) => fetch("/api/matches", { method: "POST", body: form }).then(json<MatchRow>),
  remove: (id: number) => fetch(`/api/matches/${id}`, { method: "DELETE" }),
  process: (id: number) => fetch(`/api/matches/${id}/process`, { method: "POST" }).then(json<MatchRow>),
  analysis: (id: number) => fetch(`/api/matches/${id}/analysis`).then(json<Analysis>),
  landmarks: () => fetch("/api/landmarks").then(json<{ landmarks: Record<string, [number, number]> }>),
  calibrate: (id: number, body: { image_size: [number, number]; points: Record<string, [number, number]> }) =>
    fetch(`/api/matches/${id}/calibration`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }).then(json<{ mean_error_m: number; outliers: string[]; hint: string; points: number }>),
  file: (id: number, name: string) => `/api/matches/${id}/files/${name}`,
  frame: (id: number) => `/api/matches/${id}/frame.jpg`,
};
