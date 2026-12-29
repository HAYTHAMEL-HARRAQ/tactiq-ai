import { useEffect, useState } from "react";
import { BASE } from "./api";

// A free server sleeps after a while without visitors and takes about a minute to wake up.
// When the dashboard is hosted apart from the API (Vercel), say so instead of looking broken.
export const ServerStatus = () => {
  const [state, setState] = useState<"checking" | "waking" | "ok" | "down">("checking");

  useEffect(() => {
    if (!BASE) return;
    let alive = true;
    const started = Date.now();
    const slow = window.setTimeout(() => alive && setState((s) => (s === "checking" ? "waking" : s)), 2500);
    const ping = async () => {
      try {
        const r = await fetch(`${BASE}/api/health`, { cache: "no-store" });
        if (r.ok) {
          if (alive) setState("ok");
          return;
        }
      } catch {
        // still asleep or starting
      }
      if (!alive) return;
      if (Date.now() - started > 180_000) setState("down");
      else window.setTimeout(ping, 4000);
    };
    ping();
    return () => { alive = false; window.clearTimeout(slow); };
  }, []);

  if (!BASE || state === "ok" || state === "checking") return null;
  return (
    <p className={`server-note ${state === "down" ? "error" : "muted"}`} role="status">
      {state === "waking"
        ? "Waking up the analysis server. It sleeps when nobody uses it and takes about a minute to start."
        : "The analysis server is not answering. Try again in a few minutes."}
    </p>
  );
};
