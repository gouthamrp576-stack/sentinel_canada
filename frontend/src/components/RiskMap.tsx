// Leaflet map of feed items, coloured by predicted risk band.
import { useEffect } from "react";
import { CircleMarker, MapContainer, TileLayer, Tooltip, useMap } from "react-leaflet";
import type { FeedItem } from "../api";
import { BAND_COLOR, pct } from "./ui";

function FitTo({ center, zoom }: { center: [number, number]; zoom: number }) {
  const map = useMap();
  useEffect(() => {
    map.setView(center, zoom);
  }, [center[0], center[1], zoom]); // eslint-disable-line react-hooks/exhaustive-deps
  return null;
}

interface Props {
  items: FeedItem[];
  onSelect?: (item: FeedItem) => void;
  selectedId?: string | null;
  center?: [number, number];
  zoom?: number;
  height?: string;
}

export default function RiskMap({ items, onSelect, selectedId, center = [56, -96], zoom = 4, height = "560px" }: Props) {
  return (
    <div style={{ height }} className="overflow-hidden rounded-xl border border-slate-200">
      <MapContainer center={center} zoom={zoom} style={{ height: "100%", width: "100%" }} scrollWheelZoom>
        <FitTo center={center} zoom={zoom} />
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
        />
        {items.map((it) => {
          const color = BAND_COLOR[it.band ?? "none"];
          const selected = it.id === selectedId;
          return (
            <CircleMarker
              key={it.id}
              center={[it.lat, it.lon]}
              radius={selected ? 11 : it.band === "high" ? 8 : 6}
              pathOptions={{ color: selected ? "#111827" : color, fillColor: color, fillOpacity: 0.8, weight: selected ? 3 : 1 }}
              eventHandlers={{ click: () => onSelect?.(it) }}
            >
              <Tooltip>
                <div className="text-xs">
                  <div className="font-semibold">{it.label}</div>
                  {it.probability !== null && <div>Risk: {pct(it.probability)}</div>}
                  {it.hazard === "flood" && it.details.level_m != null && (
                    <div>
                      Level {it.details.level_m} m / flood {it.details.flood_level_m ?? "?"} m
                    </div>
                  )}
                </div>
              </Tooltip>
            </CircleMarker>
          );
        })}
      </MapContainer>
    </div>
  );
}

export function Legend() {
  return (
    <div className="flex flex-wrap items-center gap-3 text-xs text-slate-600">
      {[
        ["high", "High risk – act first"],
        ["uncertain", "Uncertain – monitor"],
        ["low", "Lower risk – not safe"],
        ["none", "Not scored"],
      ].map(([b, l]) => (
        <span key={b} className="flex items-center gap-1">
          <span className="inline-block h-3 w-3 rounded-full" style={{ background: BAND_COLOR[b] }} />
          {l}
        </span>
      ))}
    </div>
  );
}
