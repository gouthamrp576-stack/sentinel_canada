// Screen 3 - Action plans: drafted alerts waiting for approval; edit, approve or reject; history.
import { useEffect, useState } from "react";
import { api, type Plan } from "../api";
import { Card, ErrorBox, Spinner } from "../components/ui";

const TABS = ["pending", "approved", "rejected"] as const;

function PlanCard({ plan, onDone }: { plan: Plan; onDone: (msg: string) => void }) {
  const [text, setText] = useState(plan.alert_text);
  const [name, setName] = useState(() => localStorageGet("approver") ?? "");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const decide = async (decision: "approved" | "rejected") => {
    if (name.trim().length < 2) {
      setError("Enter your name - every decision is logged.");
      return;
    }
    setBusy(true);
    setError(null);
    localStorageSet("approver", name);
    try {
      const r = await api.decide(plan.id, decision, name, text !== plan.alert_text ? text : undefined, note || undefined);
      const d = Object.entries(r.delivery).map(([k, v]) => `${k}: ${v}`).join(", ");
      onDone(`Plan #${plan.id} ${r.status}${d ? ` — delivery ${d}` : ""}`);
    } catch (e: any) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  };

  const editable = plan.status === "pending";
  return (
    <Card
      title={`Plan #${plan.id} · ${plan.hazard}`}
      right={<span className="text-xs text-slate-500">{new Date(plan.created_at).toLocaleString()}</span>}
    >
      <p className="mb-3 text-sm text-slate-700">{plan.summary}</p>
      {plan.communities.length > 0 && (
        <div className="mb-2 flex flex-wrap gap-1">
          {plan.communities.map((c) => (
            <span key={c} className="rounded bg-slate-100 px-2 py-0.5 text-xs">
              {c}
            </span>
          ))}
        </div>
      )}
      <label className="text-xs font-semibold uppercase text-slate-500">Public alert text {editable && "(you can edit)"}</label>
      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        disabled={!editable}
        rows={5}
        className="mt-1 w-full rounded-lg border border-slate-300 p-2 text-sm disabled:bg-slate-50"
      />
      {plan.sources.length > 0 && (
        <div className="mt-2 text-xs text-slate-500">Evidence: {plan.sources.join(" · ")}</div>
      )}
      {editable && (
        <div className="mt-3 space-y-2">
          <div className="flex flex-wrap gap-2">
            <input value={name} onChange={(e) => setName(e.target.value)} placeholder="Your name (approver)" className="flex-1 rounded border border-slate-300 px-2 py-1.5 text-sm" />
            <input value={note} onChange={(e) => setNote(e.target.value)} placeholder="Note (optional)" className="flex-1 rounded border border-slate-300 px-2 py-1.5 text-sm" />
          </div>
          <ErrorBox error={error} />
          <div className="flex gap-2">
            <button disabled={busy} onClick={() => decide("approved")} className="rounded-lg bg-emerald-700 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-800 disabled:opacity-50">
              Approve & send (Slack + email)
            </button>
            <button disabled={busy} onClick={() => decide("rejected")} className="rounded-lg border border-slate-300 px-4 py-2 text-sm hover:bg-slate-50 disabled:opacity-50">
              Reject
            </button>
          </div>
        </div>
      )}
    </Card>
  );
}

// localStorage can throw in some contexts; it is only a convenience here.
function localStorageGet(k: string): string | null {
  try {
    return window.localStorage.getItem(k);
  } catch {
    return null;
  }
}
function localStorageSet(k: string, v: string) {
  try {
    window.localStorage.setItem(k, v);
  } catch {
    /* ignore */
  }
}

export default function PlansPage() {
  const [tab, setTab] = useState<(typeof TABS)[number]>("pending");
  const [plans, setPlans] = useState<Plan[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [flash, setFlash] = useState<string | null>(null);
  const [reload, setReload] = useState(0);

  useEffect(() => {
    setPlans(null);
    api.plans(tab).then(setPlans).catch((e) => setError(e.message));
  }, [tab, reload]);

  return (
    <div className="mx-auto max-w-3xl space-y-4">
      <div className="flex items-center justify-between">
        <div className="flex gap-1 rounded-lg bg-slate-200 p-1">
          {TABS.map((t) => (
            <button key={t} onClick={() => setTab(t)} className={`rounded-md px-3 py-1.5 text-sm capitalize ${tab === t ? "bg-white font-semibold shadow" : "text-slate-600"}`}>
              {t}
            </button>
          ))}
        </div>
        <span className="text-xs text-slate-500">Human approval is required before any alert leaves Sentinel.</span>
      </div>
      {flash && <div className="rounded-lg border border-emerald-200 bg-emerald-50 p-3 text-sm text-emerald-900">{flash}</div>}
      <ErrorBox error={error} />
      {!plans && <Spinner />}
      {plans?.length === 0 && <p className="text-sm text-slate-500">No {tab} plans. Ask the Commander to draft an alert.</p>}
      {plans?.map((p) => (
        <PlanCard
          key={p.id}
          plan={p}
          onDone={(m) => {
            setFlash(m);
            setReload((r) => r + 1);
          }}
        />
      ))}
    </div>
  );
}
