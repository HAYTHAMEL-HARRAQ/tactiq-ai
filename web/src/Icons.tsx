import type { ReactNode } from "react";

const Svg = ({ children }: { children: ReactNode }) => (
  <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={1.8} strokeLinecap="round" strokeLinejoin="round" aria-hidden>
    {children}
  </svg>
);

export const Icon = {
  overview: () => <Svg><rect x="3" y="3" width="7" height="9" rx="1.5" /><rect x="14" y="3" width="7" height="5" rx="1.5" /><rect x="14" y="12" width="7" height="9" rx="1.5" /><rect x="3" y="16" width="7" height="5" rx="1.5" /></Svg>,
  match: () => <Svg><rect x="2.5" y="5" width="19" height="14" rx="2" /><path d="M12 5v14" /><circle cx="12" cy="12" r="2.6" /><path d="M2.5 9.5h3v5h-3M21.5 9.5h-3v5h3" /></Svg>,
  players: () => <Svg><circle cx="12" cy="7.5" r="3.5" /><path d="M5 20c.8-3.7 3.6-6 7-6s6.2 2.3 7 6" /></Svg>,
  teams: () => <Svg><circle cx="8" cy="8" r="3" /><circle cx="16.5" cy="9" r="2.5" /><path d="M2.5 19c.6-3 2.8-5 5.5-5s4.9 2 5.5 5M14 14.3c.8-.3 1.6-.4 2.5-.4 2.3 0 4.2 1.7 4.8 4.6" /></Svg>,
  analytics: () => <Svg><path d="M4 20V10M10 20V4M16 20v-7M22 20H2" /></Svg>,
  projects: () => <Svg><path d="M3 7.5A1.5 1.5 0 0 1 4.5 6H9l2 2.5h8.5A1.5 1.5 0 0 1 21 10v8.5a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 18.5z" /></Svg>,
  search: () => <Svg><circle cx="11" cy="11" r="6.5" /><path d="m20 20-4.2-4.2" /></Svg>,
  plus: () => <Svg><path d="M12 5v14M5 12h14" /></Svg>,
  play: () => <Svg><path d="M7 5l12 7-12 7z" fill="currentColor" /></Svg>,
  pause: () => <Svg><path d="M8 5v14M16 5v14" /></Svg>,
  back: () => <Svg><path d="M14 6l-6 6 6 6" /></Svg>,
  next: () => <Svg><path d="M10 6l6 6-6 6" /></Svg>,
  report: () => <Svg><path d="M7 3h7l5 5v13H7z" /><path d="M14 3v5h5M10 13h6M10 17h6" /></Svg>,
  clips: () => <Svg><rect x="3" y="5" width="18" height="14" rx="2" /><path d="M10 9.5v5l4-2.5z" fill="currentColor" /><path d="M3 9h3M3 15h3M18 9h3M18 15h3" /></Svg>,
  scout: () => <Svg><circle cx="10.5" cy="10.5" r="6.5" /><path d="m20 20-4.6-4.6M10.5 7v7M7 10.5h7" /></Svg>,
  pen: () => <Svg><path d="M4 20l4.5-1 10-10a2.1 2.1 0 0 0-3-3l-10 10z" /><path d="M14 7l3 3" /></Svg>,
  spark: () => <Svg><path d="M12 3l2.2 5.8L20 11l-5.8 2.2L12 19l-2.2-5.8L4 11l5.8-2.2z" /></Svg>,
};
