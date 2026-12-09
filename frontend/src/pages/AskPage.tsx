// Screen 2 - Ask Sentinel: chat with the Commander; shows answer, tools used and why, sources, confidence.
import { useEffect, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { api, type AskOut, type EventInfo } from "../api";
import { Card, ErrorBox, Markdown, Spinner } from "../components/ui";

const EXAMPLES = [
  "Which fires should we attack first, and is anyone in danger?",
  "Will the Ottawa River at Britannia (02KF005) flood in the next 48 hours?",
  "What should residents do to prepare for an evacuation order during a wildfire?",
  "Are there any severe weather warnings in Ontario right now?",
  "Draft an evacuation-readiness alert for the communities nearest the riskiest fire.",
];

const CONF_STYLE: Record<string, string> = {
  high: "bg-emerald-100 text-emerald-800",
  medium: "bg-amber-100 text-amber-800",
  low: "bg-red-100 text-red-800",
};

interface Turn {
  question: string;
  result: AskOut;
}

export default function AskPage() {
  const [params] = useSearchParams();
  const [question, setQuestion] = useState(params.get("q") ?? "");
  const [events, setEvents] = useState<EventInfo[]>([]);
  const [eventId, setEventId] = useState<number | "">("");
  const [hour, setHour] = useState(48);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.events().then(setEvents).catch(() => setEvents([]));
  }, []);

  const send = async (q: string) => {
    if (q.trim().length < 3) return;
    setLoading(true);
    setError(null);
    try {
      const result = await api.ask(q, eventId === "" ? undefined : eventId, eventId === "" ? undefined : hour);
      setTurns((t) => [{ question: q, result }, ...t]);
      setQuestion("");
    } catch (e: any) {
      setError(e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="grid gap-4 lg:grid-cols-[1fr_320px]">
      <div className="space-y-4">
        <Card title="Ask the Commander">
          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) send(question);
            }}
            rows={3}
            placeholder="e.g. Which fires should we attack first, and is anyone in danger?"
            className="w-full rounded-lg border border-slate-300 p-3 text-sm focus:border-red-600 focus:outline-none"
          />
          <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 text-xs text-slate-600">
              <label>Answer as of</label>
              <select
                value={eventId}
                onChange={(e) => setEventId(e.target.value === "" ? "" : Number(e.target.value))}
                className="rounded border border-slate-300 px-2 py-1"
              >
                <option value="">Now (live data)</option>
                {events.map((ev) => (
                  <option key={ev.id} value={ev.id}>
                    Time Machine: {ev.name}
                  </option>
                ))}
              </select>
              {eventId !== "" && (
                <label className="flex items-center gap-1">
                  hour
                  <input type="number" min={0} value={hour} onChange={(e) => setHour(Number(e.target.value))} className="w-20 rounded border border-slate-300 px-2 py-1" />
                </label>
              )}
            </div>
            <button
              disabled={loading || question.trim().length < 3}
              onClick={() => send(question)}
              className="rounded-lg bg-red-700 px-4 py-2 text-sm font-semibold text-white hover:bg-red-800 disabled:opacity-50"
            >
              {loading ? "Thinking..." : "Ask (Ctrl+Enter)"}
            </button>
          </div>
        </Card>
        <ErrorBox error={error} />
        {loading && <Spinner label="The Commander is calling tools..." />}

        {turns.map((t, i) => (
          <Card key={i}>
            <div className="mb-3 rounded-lg bg-slate-100 p-3 text-sm font-medium text-slate-800">{t.question}</div>
            <div className="mb-3 flex flex-wrap items-center gap-2 text-xs">
              <span className={`rounded px-2 py-0.5 font-semibold ${CONF_STYLE[t.result.confidence]}`}>
                Confidence: {t.result.confidence}
              </span>
              <span className="text-slate-500">
                {t.result.tools_used.length} tool calls · {(t.result.latency_ms / 1000).toFixed(1)} s · prompt {t.result.prompt_version}
              </span>
              {t.result.plan_id && (
                <Link to="/plans" className="rounded bg-amber-100 px-2 py-0.5 font-semibold text-amber-900 underline">
                  Plan #{t.result.plan_id} waiting for approval →
                </Link>
              )}
            </div>
            <Markdown text={t.result.answer} />

            <div className="mt-4 grid gap-3 md:grid-cols-2">
              <div>
                <div className="mb-1 text-xs font-semibold uppercase text-slate-500">Tools used and why</div>
                <ol className="space-y-2">
                  {t.result.tools_used.map((c, j) => (
                    <li key={j} className="rounded-lg border border-slate-200 p-2 text-xs">
                      <div className="font-mono font-semibold text-red-800">
                        {j + 1}. {c.tool}
                      </div>
                      <div className="text-slate-700">Why: {c.why}</div>
                      <div className="text-slate-500">Result: {c.result_summary}</div>
                    </li>
                  ))}
                  {t.result.tools_used.length === 0 && <li className="text-xs text-slate-500">No tools called.</li>}
                </ol>
              </div>
              <div>
                <div className="mb-1 text-xs font-semibold uppercase text-slate-500">Sources</div>
                <ul className="space-y-2">
                  {t.result.sources.map((s, j) => (
                    <li key={j} className="rounded-lg border border-slate-200 p-2 text-xs">
                      <div className="font-semibold text-slate-800">
                        {s.url ? (
                          <a href={s.url} target="_blank" rel="noreferrer" className="underline">
                            {s.document}
                          </a>
                        ) : (
                          s.document
                        )}
                        {s.page ? `, p. ${s.page}` : ""}
                      </div>
                      {s.snippet && <div className="mt-1 text-slate-500">“{s.snippet}…”</div>}
                    </li>
                  ))}
                  {t.result.sources.length === 0 && <li className="text-xs text-slate-500">No sources.</li>}
                </ul>
              </div>
            </div>
          </Card>
        ))}
      </div>

      <div className="space-y-4">
        <Card title="Try these">
          <ul className="space-y-2">
            {EXAMPLES.map((q) => (
              <li key={q}>
                <button onClick={() => setQuestion(q)} className="w-full rounded-lg border border-slate-200 p-2 text-left text-sm hover:bg-slate-50">
                  {q}
                </button>
              </li>
            ))}
          </ul>
        </Card>
        <Card title="How to read answers">
          <ul className="ml-4 list-disc space-y-1 text-xs text-slate-600">
            <li>Every fact comes from a tool shown on the left; every action cites a guide page.</li>
            <li>If no guide matches, Sentinel says "No matching guidance found" instead of guessing.</li>
            <li>SHAP reasons show what the model relied on, not what causes fires.</li>
            <li>Nothing is sent without human approval on the Action plans screen.</li>
          </ul>
        </Card>
      </div>
    </div>
  );
}
