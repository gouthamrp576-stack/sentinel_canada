// Screen 4 - Time Machine: replay a real past event hour by hour; compare predictions with what happened.
import { useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, type EventInfo, type ReplayOut } from "../api";
import RiskMap, { Legend as MapLegend } from "../components/RiskMap";
import { BandBadge, Card, ErrorBox, Spinner, pct } from "../components/ui";

export default function TimeMachinePage() {
  const [events, setEvents] = useState<EventInfo[] | null>(null);
  const [eventId, setEventId] = useState<number | null>(null);
  const [hour, setHour] = useState(0);
  const [data, setData] = useState<ReplayOut | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [playing, setPlaying] = useState(false);

  useEffect(() => {
    api
      .events()
      .then((evs) => {
        setEvents(evs);
        if (evs.length) setEventId(evs[0].id);
      })
      .catch((e) => setError(e.message));
  }, []);

  useEffect(() => {
    if (eventId === null) return;
    api
      .replay(eventId, hour)
      .then((d) => (setData(d), setError(null)))
      .catch((e) => setError(e.message));
  }, [eventId, hour]);

  // Play: advance 6 h per tick
  useEffect(() => {
    if (!playing || !data) return;
    const t = setInterval(() => {
      setHour((h) => {
        const step = data.event.hazard === "weather" ? 1 : 6;
        if (h + step > data.total_hours) {
          setPlaying(false);
          return data.total_hours;
        }
        return h + step;
      });
    }, 900);
    return () => clearInterval(t);
  }, [playing, data]);

  const ev = data?.event;
  const center: [number, number] = ev ? [ev.center_lat, ev.center_lon] : [56, -96];
  const zoom = ev?.hazard === "fire" ? 7 : 10;

  const floodChart = useMemo(() => {
    if (!data || data.event.hazard !== "flood") return [];
    const byDate: Record<string, any> = {};
    for (const r of data.timeline) {
      const d = r.date.slice(0, 10);
      byDate[d] = byDate[d] ?? { date: d };
      byDate[d][`${r.station_id}_known`] = r.known ? r.level_m : null;
      byDate[d][`${r.station_id}_after`] = r.level_m;
      byDate[d][`${r.station_id}_flood`] = r.flood_level_m;
    }
    return Object.values(byDate);
  }, [data]);
  const stations = useMemo(() => Array.from(new Set((data?.timeline ?? []).map((r) => r.station_id).filter(Boolean))), [data]);

  const weatherChart = useMemo(() => {
    if (!data || data.event.hazard !== "weather") return [];
    const byT: Record<string, any> = {};
    for (const r of data.timeline) {
      const t = r.date.slice(11, 16);
      byT[t] = byT[t] ?? { time: t };
      byT[t][r.location] = r.wind;
    }
    return Object.values(byT);
  }, [data]);
  const places = useMemo(() => Array.from(new Set((data?.timeline ?? []).map((r) => r.location).filter(Boolean))), [data]);
  const COLORS = ["#dc2626", "#2563eb", "#059669", "#d97706", "#7c3aed"];

  return (
    <div className="space-y-4">
      <Card title="Replay a real Canadian event with only the data available at that moment">
        <div className="flex flex-wrap items-center gap-3">
          {events === null && <Spinner />}
          {events?.map((e) => (
            <button
              key={e.id}
              onClick={() => {
                setEventId(e.id);
                setHour(0);
                setPlaying(false);
              }}
              className={`rounded-lg border px-3 py-2 text-left text-sm ${eventId === e.id ? "border-red-600 bg-red-50" : "border-slate-200 hover:bg-slate-50"}`}
            >
              <div className="font-semibold">{e.name}</div>
              <div className="text-xs capitalize text-slate-500">
                {e.hazard} · {e.region}
              </div>
            </button>
          ))}
          {events?.length === 0 && <p className="text-sm text-slate-500">No events loaded. Run: python -m scripts.seed_db</p>}
        </div>
        {data && (
          <div className="mt-4 flex flex-wrap items-center gap-3">
            <button onClick={() => setPlaying((p) => !p)} className="rounded-lg bg-slate-900 px-3 py-1.5 text-sm text-white">
              {playing ? "Pause" : "Play"}
            </button>
            <input type="range" min={0} max={data.total_hours} value={hour} onChange={(e) => setHour(Number(e.target.value))} className="flex-1" />
            <span className="w-56 text-right text-sm font-semibold">
              {new Date(data.as_of).toLocaleString([], { dateStyle: "medium", timeStyle: "short", timeZone: "UTC" })} UTC
            </span>
          </div>
        )}
      </Card>
      <ErrorBox error={error} />

      {data && (
        <div className="grid gap-4 lg:grid-cols-[1fr_380px]">
          <div className="space-y-3">
            <RiskMap items={data.items} center={center} zoom={zoom} height="440px" />
            <MapLegend />
            {data.event.hazard === "flood" && (
              <Card title="River level: known at this hour (solid) vs what happened next (dashed)">
                <ResponsiveContainer width="100%" height={260}>
                  <LineChart data={floodChart}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="date" tick={{ fontSize: 10 }} />
                    <YAxis domain={["auto", "auto"]} tick={{ fontSize: 10 }} unit=" m" />
                    <Tooltip />
                    <Legend />
                    {stations.map((s, i) => [
                      <Line key={`${s}a`} dataKey={`${s}_after`} name={`${s} actual`} stroke={COLORS[i]} strokeDasharray="4 4" dot={false} />,
                      <Line key={`${s}k`} dataKey={`${s}_known`} name={`${s} known`} stroke={COLORS[i]} strokeWidth={3} dot={false} />,
                    ])}
                    {stations.map((s, i) => {
                      const fl = (floodChart[0] as any)?.[`${s}_flood`];
                      return fl ? <ReferenceLine key={`${s}f`} y={fl} stroke={COLORS[i]} label={{ value: `${s} flood level`, fontSize: 10 }} /> : null;
                    })}
                  </LineChart>
                </ResponsiveContainer>
              </Card>
            )}
            {data.event.hazard === "weather" && (
              <Card title="Wind gusts by neighbourhood (km/h)">
                <ResponsiveContainer width="100%" height={260}>
                  <LineChart data={weatherChart}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="time" tick={{ fontSize: 10 }} />
                    <YAxis tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Legend />
                    <ReferenceLine y={90} stroke="#dc2626" strokeDasharray="3 3" label={{ value: "damaging gusts", fontSize: 10 }} />
                    {places.map((p, i) => (
                      <Line key={p} dataKey={p} stroke={COLORS[i % COLORS.length]} dot={false} />
                    ))}
                  </LineChart>
                </ResponsiveContainer>
              </Card>
            )}
            {data.event.hazard === "fire" && (
              <Card title="New fires per day">
                <ResponsiveContainer width="100%" height={200}>
                  <BarChart data={data.timeline}>
                    <CartesianGrid strokeDasharray="3 3" />
                    <XAxis dataKey="date" tick={{ fontSize: 10 }} />
                    <YAxis allowDecimals={false} tick={{ fontSize: 10 }} />
                    <Tooltip />
                    <Bar dataKey="new_fires" fill="#dc2626" />
                  </BarChart>
                </ResponsiveContainer>
              </Card>
            )}
          </div>

          <div className="space-y-4">
            <Card title="What really happened">
              <p className="text-sm text-slate-700">{data.event.outcome}</p>
            </Card>
            {data.event.hazard === "fire" && (
              <>
                <Card title="Sentinel vs reality (fires visible so far)">
                  <div className="grid grid-cols-3 gap-2 text-center">
                    <Stat label="Escapes caught" value={data.summary.escaped_caught} tone="good" />
                    <Stat label="Escapes missed" value={data.summary.escaped_missed} tone="bad" />
                    <Stat label="False alarms" value={data.summary.false_alarms} tone="warn" />
                  </div>
                  <p className="mt-2 text-xs text-slate-500">
                    {data.summary.fires_visible} of {data.summary.fires_total} fires reported by this hour. Final sizes come from the National Fire Database and were never shown to the model.
                  </p>
                </Card>
                <Card title="Predicted (day 1) vs final size">
                  <div className="max-h-96 overflow-auto">
                    <table className="w-full text-xs">
                      <thead className="text-left text-slate-500">
                        <tr>
                          <th className="py-1">Fire</th>
                          <th>Predicted</th>
                          <th>Band</th>
                          <th className="text-right">Final ha</th>
                        </tr>
                      </thead>
                      <tbody>
                        {[...data.items]
                          .sort((a, b) => (b.probability ?? 0) - (a.probability ?? 0))
                          .map((it) => {
                            const escaped = (it.details.final_size_ha ?? 0) > 200;
                            return (
                              <tr key={it.id} className="border-t border-slate-100">
                                <td className="py-1">#{it.details.fire_id}</td>
                                <td>{pct(it.probability)}</td>
                                <td>
                                  <BandBadge band={it.band} />
                                </td>
                                <td className={`text-right font-semibold ${escaped ? "text-red-700" : "text-slate-600"}`}>
                                  {it.details.final_size_ha?.toLocaleString(undefined, { maximumFractionDigits: 1 }) ?? "–"}
                                </td>
                              </tr>
                            );
                          })}
                      </tbody>
                    </table>
                  </div>
                </Card>
              </>
            )}
            {data.event.hazard === "flood" && data.summary.peak_level_m && (
              <Card title="Peak">
                <p className="text-sm">
                  Peak {data.summary.peak_level_m} m on {data.summary.peak_at.slice(0, 10)} (flood level proxy {data.summary.flood_level_m?.toFixed(2)} m).
                </p>
              </Card>
            )}
            {data.event.hazard === "weather" && (
              <Card title="Peak gust">
                <p className="text-2xl font-bold">{data.summary.max_gust_kmh} km/h</p>
              </Card>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

function Stat({ label, value, tone }: { label: string; value: number | undefined; tone: "good" | "bad" | "warn" }) {
  const c = tone === "good" ? "text-emerald-700" : tone === "bad" ? "text-red-700" : "text-amber-700";
  return (
    <div className="rounded-lg bg-slate-50 p-2">
      <div className={`text-2xl font-bold ${c}`}>{value ?? 0}</div>
      <div className="text-xs text-slate-500">{label}</div>
    </div>
  );
}
