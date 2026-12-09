// Screen 1 - Live map: fires, river stations and weather warnings coloured by predicted risk.
import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { api, type FeedItem, type FeedOut } from "../api";
import RiskMap, { Legend } from "../components/RiskMap";
import { BandBadge, Card, ErrorBox, Spinner, pct } from "../components/ui";

const HAZARDS = [
  { id: "fire", label: "Wildfires" },
  { id: "flood", label: "Rivers & floods" },
  { id: "weather", label: "Weather warnings" },
];

export default function LiveMapPage() {
  const [hazard, setHazard] = useState("flood");
  const [feed, setFeed] = useState<FeedOut | null>(null);
  const [selected, setSelected] = useState<FeedItem | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const navigate = useNavigate();

  useEffect(() => {
    let alive = true;
    const load = () => {
      setLoading(true);
      api
        .feed(hazard)
        .then((f) => alive && (setFeed(f), setError(null)))
        .catch((e) => alive && setError(e.message))
        .finally(() => alive && setLoading(false));
    };
    load();
    setSelected(null);
    const t = setInterval(load, 60000); // refresh every minute
    return () => {
      alive = false;
      clearInterval(t);
    };
  }, [hazard]);

  const ranked = [...(feed?.items ?? [])].sort((a, b) => (b.probability ?? -1) - (a.probability ?? -1));

  const askAbout = (it: FeedItem) => {
    const q =
      it.hazard === "fire"
        ? `Fire #${it.details.fire_id} at ${it.lat.toFixed(2)}, ${it.lon.toFixed(2)}: how likely is it to escape, and which communities are at risk?`
        : it.hazard === "flood"
          ? `Will station ${it.details.station_id} (${it.label}) flood in the next 48 hours, and what should residents do?`
          : `There is a weather warning for ${it.details.region}: "${it.label}". What should the city prepare?`;
    navigate(`/ask?q=${encodeURIComponent(q)}`);
  };

  return (
    <div className="grid gap-4 lg:grid-cols-[1fr_340px]">
      <div className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex gap-1 rounded-lg bg-slate-200 p-1">
            {HAZARDS.map((h) => (
              <button
                key={h.id}
                onClick={() => setHazard(h.id)}
                className={`rounded-md px-3 py-1.5 text-sm ${hazard === h.id ? "bg-white font-semibold shadow" : "text-slate-600"}`}
              >
                {h.label}
              </button>
            ))}
          </div>
          <Legend />
        </div>
        <ErrorBox error={error} />
        <RiskMap items={feed?.items ?? []} onSelect={setSelected} selectedId={selected?.id} />
        <div className="flex items-center justify-between text-xs text-slate-500">
          <span>
            {feed ? `${feed.count} ${hazard} items · live · updated ${new Date(feed.as_of).toLocaleTimeString()}` : ""}
          </span>
          {loading && <Spinner label="Refreshing" />}
        </div>
        {hazard === "fire" && feed && feed.count === 0 && (
          <div className="rounded-lg border border-slate-200 bg-white p-3 text-sm text-slate-600">
            No active satellite hotspots in Canada right now (hotspots are mapped May–September). Open the{" "}
            <button className="font-semibold text-red-700 underline" onClick={() => navigate("/time-machine")}>
              Time Machine
            </button>{" "}
            to replay a real fire outbreak.
          </div>
        )}
      </div>

      <div className="space-y-4">
        <Card title="Selected">
          {!selected ? (
            <p className="text-sm text-slate-500">Click a marker on the map.</p>
          ) : (
            <div className="space-y-2 text-sm">
              <div className="font-semibold text-slate-800">{selected.label}</div>
              <div className="flex items-center gap-2">
                <BandBadge band={selected.band} />
                {selected.probability !== null && <span className="text-2xl font-bold">{pct(selected.probability)}</span>}
              </div>
              {selected.hazard === "fire" && selected.probability !== null && (
                <p className="text-slate-600">chance this fire grows past 200 ha</p>
              )}
              {selected.details.reasons?.length > 0 && (
                <div>
                  <div className="text-xs font-semibold uppercase text-slate-500">Top reasons (SHAP)</div>
                  <ul className="ml-4 list-disc text-slate-700">
                    {selected.details.reasons.map((r: string) => (
                      <li key={r}>{r}</li>
                    ))}
                  </ul>
                </div>
              )}
              {selected.hazard === "flood" && (
                <dl className="grid grid-cols-2 gap-1 text-slate-700">
                  <dt>Level</dt>
                  <dd>{selected.details.level_m ?? "–"} m</dd>
                  <dt>Flood level</dt>
                  <dd>{selected.details.flood_level_m ?? "–"} m</dd>
                  <dt>Flow</dt>
                  <dd>{selected.details.flow ?? "–"} m³/s</dd>
                </dl>
              )}
              <div className="text-xs text-slate-500">
                Observed {selected.observed_at ? new Date(selected.observed_at).toLocaleString() : "–"}
              </div>
              <button onClick={() => askAbout(selected)} className="w-full rounded-lg bg-red-700 px-3 py-2 text-white hover:bg-red-800">
                Ask Sentinel about this
              </button>
            </div>
          )}
        </Card>
        <Card title={hazard === "fire" ? "Fires ranked by escape risk" : "Items"}>
          <ol className="max-h-80 space-y-1 overflow-auto text-sm">
            {ranked.slice(0, 25).map((it) => (
              <li key={it.id}>
                <button onClick={() => setSelected(it)} className="flex w-full items-center justify-between rounded px-2 py-1 text-left hover:bg-slate-100">
                  <span className="truncate">{it.label}</span>
                  <span className="ml-2 shrink-0 text-xs font-semibold">{it.probability !== null ? pct(it.probability) : ""}</span>
                </button>
              </li>
            ))}
            {ranked.length === 0 && <li className="text-slate-500">Nothing to show yet.</li>}
          </ol>
        </Card>
      </div>
    </div>
  );
}
