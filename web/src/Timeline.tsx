import type { ReactNode } from "react";

/** The match on a time axis, one row per kind of event, the way analysts code a game. In each
 * row the first team's events sit on the upper half and the second team's on the lower half, so
 * the teams can be told apart without colour. The yellow line is the moment on screen. */

export type TlItem = { id: string; start: number; end?: number; team?: number | null; colour: string; title: string; selected?: boolean };
export type TlRow = { key: string; label: string; items: TlItem[] };
export type TlBand = { start: number; end: number; kind: string; title: string };

const clock = (s: number) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const STEPS = [5, 10, 15, 30, 60, 120, 300, 600, 900, 1800];

export const Timeline = ({ rows, dur, now, bands = [], onSeek, onItem, onRow, empty }: {
  rows: TlRow[]; dur: number; now: number; bands?: TlBand[];
  onSeek: (t: number) => void; onItem?: (id: string, start: number) => void; onRow?: (key: string) => void; empty?: ReactNode;
}) => {
  if (!dur) return null;
  const at = (t: number) => `${(Math.max(0, Math.min(dur, t)) / dur) * 100}%`;
  const seek = (e: React.MouseEvent<HTMLElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    onSeek(((e.clientX - r.left) / r.width) * dur);
  };
  const step = STEPS.find((s) => dur / s <= 10) ?? 3600;
  const ticks = Array.from({ length: Math.floor(dur / step) + 1 }, (_, i) => i * step).filter((t) => t < dur * 0.97);
  const play = <b className="tl-play" style={{ left: at(now) }} />;
  return (
    <div className="tl" aria-label="Timeline">
      <div className="tl-scroll">
        <div className="tl-row tl-ruler">
          <span />
          <div onClick={seek}>
            {ticks.map((t) => <span key={t} style={{ left: at(t) }}>{clock(t)}</span>)}
            {play}
          </div>
        </div>
        {rows.map((r) => (
          <div className="tl-row" key={r.key}>
            {onRow
              ? <button className="tl-label" onClick={() => onRow(r.key)} title={`List every “${r.label}”`}><span>{r.label}</span><small>{r.items.length}</small></button>
              : <div className="tl-label"><span>{r.label}</span><small>{r.items.length}</small></div>}
            <div className="tl-lane" onClick={seek}>
              {bands.map((b) => <span key={b.start} className={`shot-band ${b.kind}`} title={b.title} style={{ left: at(b.start), width: `${((b.end - b.start) / dur) * 100}%` }} />)}
              {r.items.map((x) => (
                <i key={x.id} title={x.title} className={`${x.team === 0 || x.team === 1 ? `t${x.team}` : ""}${x.selected ? " sel" : ""}`}
                  style={{ left: at(x.start), width: x.end != null ? `${(Math.max(0, x.end - x.start) / dur) * 100}%` : undefined, background: x.colour }}
                  onClick={(e) => { e.stopPropagation(); if (onItem) onItem(x.id, x.start); else onSeek(x.start); }} />
              ))}
              {play}
            </div>
          </div>
        ))}
        {rows.length === 0 && empty}
      </div>
    </div>
  );
};
