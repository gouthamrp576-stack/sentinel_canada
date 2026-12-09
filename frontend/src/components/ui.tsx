// Small shared UI pieces: risk colours, badges, cards, a tiny markdown renderer.
import type { ReactNode } from "react";
import type { Band } from "../api";

export const BAND_COLOR: Record<string, string> = {
  high: "#dc2626",
  uncertain: "#f59e0b",
  low: "#2563eb",
  none: "#64748b",
};

export function bandLabel(band: Band | null | undefined): string {
  if (band === "high") return "HIGH";
  if (band === "uncertain") return "UNCERTAIN";
  if (band === "low") return "LOWER (not safe)";
  return "not scored";
}

export function BandBadge({ band }: { band: Band | null | undefined }) {
  const cls =
    band === "high"
      ? "bg-red-100 text-red-800 border-red-300"
      : band === "uncertain"
        ? "bg-amber-100 text-amber-800 border-amber-300"
        : band === "low"
          ? "bg-blue-100 text-blue-800 border-blue-300"
          : "bg-slate-100 text-slate-600 border-slate-300";
  return <span className={`inline-block rounded border px-2 py-0.5 text-xs font-semibold ${cls}`}>{bandLabel(band)}</span>;
}

export function Card({ title, children, right }: { title?: string; children: ReactNode; right?: ReactNode }) {
  return (
    <section className="rounded-xl border border-slate-200 bg-white p-4 shadow-sm">
      {(title || right) && (
        <div className="mb-3 flex items-center justify-between gap-2">
          {title && <h2 className="text-sm font-semibold uppercase tracking-wide text-slate-500">{title}</h2>}
          {right}
        </div>
      )}
      {children}
    </section>
  );
}

export function ErrorBox({ error }: { error: string | null }) {
  if (!error) return null;
  return <div className="rounded-lg border border-red-200 bg-red-50 p-3 text-sm text-red-800">{error}</div>;
}

export function Spinner({ label = "Loading..." }: { label?: string }) {
  return (
    <div className="flex items-center gap-2 text-sm text-slate-500">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-slate-300 border-t-red-600" />
      {label}
    </div>
  );
}

export function pct(p: number | null | undefined): string {
  return p === null || p === undefined ? "–" : `${Math.round(p * 100)}%`;
}

// Minimal markdown: headings, **bold**, `code`, lists, paragraphs. Enough for the agent's fixed format.
function inline(text: string): ReactNode[] {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|_[^_]+_)/g);
  return parts.map((p, i) => {
    if (p.startsWith("**") && p.endsWith("**")) return <strong key={i}>{p.slice(2, -2)}</strong>;
    if (p.startsWith("`") && p.endsWith("`"))
      return (
        <code key={i} className="rounded bg-slate-100 px-1 text-[0.85em]">
          {p.slice(1, -1)}
        </code>
      );
    if (p.startsWith("_") && p.endsWith("_") && p.length > 2) return <em key={i}>{p.slice(1, -1)}</em>;
    return <span key={i}>{p}</span>;
  });
}

export function Markdown({ text }: { text: string }) {
  const lines = text.split("\n");
  const out: ReactNode[] = [];
  let list: ReactNode[] = [];
  let ordered = false;
  const flush = () => {
    if (list.length) {
      out.push(
        ordered ? (
          <ol key={out.length} className="ml-5 list-decimal space-y-1">{list}</ol>
        ) : (
          <ul key={out.length} className="ml-5 list-disc space-y-1">{list}</ul>
        ),
      );
      list = [];
    }
  };
  lines.forEach((raw, i) => {
    const line = raw.trimEnd();
    const ol = line.match(/^\s*\d+[.)]\s+(.*)/);
    const ul = line.match(/^\s*[-*•]\s+(.*)/);
    if (ol || ul) {
      const isOl = !!ol;
      if (list.length && isOl !== ordered) flush();
      ordered = isOl;
      list.push(<li key={i}>{inline((ol ?? ul)![1])}</li>);
      return;
    }
    flush();
    if (/^#{1,4}\s/.test(line)) {
      out.push(<h3 key={i} className="mt-3 font-semibold text-slate-800">{inline(line.replace(/^#+\s/, ""))}</h3>);
    } else if (line.trim()) {
      out.push(<p key={i} className="mt-2">{inline(line)}</p>);
    }
  });
  flush();
  return <div className="text-sm leading-relaxed text-slate-700">{out}</div>;
}
