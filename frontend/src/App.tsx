import { useEffect, useState } from "react";
import { NavLink, Route, Routes } from "react-router-dom";
import { api } from "./api";
import AskPage from "./pages/AskPage";
import InsightsPage from "./pages/InsightsPage";
import LiveMapPage from "./pages/LiveMapPage";
import PlansPage from "./pages/PlansPage";
import TimeMachinePage from "./pages/TimeMachinePage";

const NAV = [
  { to: "/", label: "Live map" },
  { to: "/ask", label: "Ask Sentinel" },
  { to: "/plans", label: "Action plans" },
  { to: "/time-machine", label: "Time Machine" },
  { to: "/insights", label: "Model insights" },
];

function HealthDot() {
  const [status, setStatus] = useState<"ok" | "degraded" | "down" | "...">("...");
  useEffect(() => {
    const check = () =>
      api
        .health()
        .then((h) => setStatus(h.status === "ok" ? "ok" : "degraded"))
        .catch(() => setStatus("down"));
    check();
    const t = setInterval(check, 30000);
    return () => clearInterval(t);
  }, []);
  const color = status === "ok" ? "bg-emerald-400" : status === "degraded" ? "bg-amber-400" : status === "down" ? "bg-red-500" : "bg-slate-400";
  return (
    <span className="flex items-center gap-1.5 text-xs text-slate-300" title="GET /health">
      <span className={`h-2.5 w-2.5 rounded-full ${color}`} /> API {status}
    </span>
  );
}

export default function App() {
  return (
    <div className="min-h-screen">
      <header className="bg-slate-900 text-white">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-3">
          <div className="flex items-center gap-3">
            <img src="/favicon.svg" alt="" className="h-8 w-8" />
            <div>
              <div className="text-lg font-bold leading-tight">Sentinel Canada</div>
              <div className="text-xs text-slate-400">Predict the disaster. Protect the people. Act before the damage.</div>
            </div>
          </div>
          <nav className="flex flex-wrap gap-1">
            {NAV.map((n) => (
              <NavLink
                key={n.to}
                to={n.to}
                end={n.to === "/"}
                className={({ isActive }) =>
                  `rounded-md px-3 py-1.5 text-sm ${isActive ? "bg-red-700 text-white" : "text-slate-300 hover:bg-slate-800"}`
                }
              >
                {n.label}
              </NavLink>
            ))}
          </nav>
          <HealthDot />
        </div>
      </header>
      <div className="border-b border-amber-200 bg-amber-50 px-4 py-1.5 text-center text-xs text-amber-900">
        Decision support only. Predictions can be wrong. Always follow official evacuation orders and emergency agencies.
      </div>
      <main className="mx-auto max-w-7xl px-4 py-5">
        <Routes>
          <Route path="/" element={<LiveMapPage />} />
          <Route path="/ask" element={<AskPage />} />
          <Route path="/plans" element={<PlansPage />} />
          <Route path="/time-machine" element={<TimeMachinePage />} />
          <Route path="/insights" element={<InsightsPage />} />
        </Routes>
      </main>
    </div>
  );
}
