// Screen 5 - Model insights: evaluation, threshold, confusion matrix, SHAP, examples, agent test score.
import { useEffect, useState } from "react";
import { Bar, BarChart, CartesianGrid, Line, LineChart, ReferenceDot, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api } from "../api";
import { Card, ErrorBox, Spinner } from "../components/ui";

const f3 = (x: number | null | undefined) => (x === null || x === undefined ? "–" : x.toFixed(3));

export default function InsightsPage() {
  const [d, setD] = useState<Record<string, any> | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    api.insights().then(setD).catch((e) => setError(e.message));
  }, []);
  if (error) return <ErrorBox error={error} />;
  if (!d) return <Spinner />;
  const w = d.wildfire;
  const agent = d.agent;
  const flood = d.flood;

  return (
    <div className="space-y-4">
      {w && (
        <>
          <div className="grid gap-4 md:grid-cols-3">
            <Card title="Wildfire escape model">
              <div className="text-sm text-slate-700">
                <div>
                  Question: <b>will a new fire grow past 200 ha?</b>
                </div>
                <div className="mt-1">Version {w.version}</div>
                <div>
                  Rows: train {w.rows.train.toLocaleString()} · val {w.rows.val.toLocaleString()} · test {w.rows.test.toLocaleString()}
                </div>
                <div className="mt-1 text-xs text-slate-500">Split by time: train 2000–2018, validate 2019–2021, test 2022–2024.</div>
              </div>
            </Card>
            <Card title="Threshold">
              <div className="text-3xl font-bold text-red-700">{w.threshold.toFixed(3)}</div>
              <div className="text-xs text-slate-500">{w.threshold_rule}</div>
              <div className="mt-1 text-xs text-slate-500">Amber "uncertain" band from {w.uncertain_from.toFixed(3)}</div>
            </Card>
            <Card title="In crew terms">
              <p className="text-sm text-slate-800">{w.crew_terms}</p>
            </Card>
          </div>

          <Card title="Results: baselines vs model (test = 2022–2024, never used for tuning)">
            <table className="w-full text-sm">
              <thead className="text-left text-xs uppercase text-slate-500">
                <tr>
                  <th className="py-1">Model</th>
                  <th>Recall</th>
                  <th>Precision</th>
                  <th>F1</th>
                  <th>PR-AUC</th>
                  <th>Flagged</th>
                </tr>
              </thead>
              <tbody>
                {[
                  ["Baseline: " + w.results.baseline_fwi_rule.rule, w.results.baseline_fwi_rule.test],
                  ["Baseline: logistic regression", w.results.baseline_logreg.test],
                  ["XGBoost (Sentinel)", w.results.xgboost.test],
                ].map(([name, m]: any) => (
                  <tr key={name} className={`border-t border-slate-100 ${name.startsWith("XGBoost") ? "font-semibold" : ""}`}>
                    <td className="py-1.5">{name}</td>
                    <td>{f3(m.recall)}</td>
                    <td>{f3(m.precision)}</td>
                    <td>{f3(m.f1)}</td>
                    <td>{f3(m.pr_auc)}</td>
                    <td>{(m.flagged_share * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="mt-3 text-xs text-slate-600">
              Overfitting check (PR-AUC): train {f3(w.results.xgboost.train.pr_auc)} · validation {f3(w.results.xgboost.val.pr_auc)} · test{" "}
              {f3(w.results.xgboost.test.pr_auc)}. Accuracy is not used: with ~3% escapes, "never escapes" would be 97% accurate and useless.
            </div>
          </Card>

          <div className="grid gap-4 md:grid-cols-2">
            <Card title="Confusion matrix (test)">
              <Confusion c={w.results.xgboost.test.confusion} />
            </Card>
            <Card title="Precision–recall curve (validation) and chosen threshold">
              <ResponsiveContainer width="100%" height={230}>
                <LineChart data={w.pr_curve_val}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="recall" type="number" domain={[0, 1]} tick={{ fontSize: 10 }} label={{ value: "recall", position: "insideBottom", fontSize: 10 }} />
                  <YAxis dataKey="precision" domain={[0, 1]} tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Line dataKey="precision" dot={false} stroke="#dc2626" strokeWidth={2} />
                  <ReferenceDot x={w.results.xgboost.val.recall} y={w.results.xgboost.val.precision} r={6} fill="#111827" />
                </LineChart>
              </ResponsiveContainer>
            </Card>
          </div>

          <div className="grid gap-4 md:grid-cols-2">
            <Card title="What drives predictions (mean |SHAP|, test set)">
              <ResponsiveContainer width="100%" height={340}>
                <BarChart data={w.feature_importance.slice(0, 12)} layout="vertical" margin={{ left: 40 }}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis type="number" tick={{ fontSize: 10 }} />
                  <YAxis type="category" dataKey="feature" width={170} tick={{ fontSize: 10 }} />
                  <Tooltip />
                  <Bar dataKey="mean_abs_shap" fill="#dc2626" />
                </BarChart>
              </ResponsiveContainer>
              <p className="text-xs text-slate-500">SHAP shows what the model relied on, not what causes fires. It can mislead in conditions rare in training data (e.g. record heat).</p>
            </Card>
            <Card title="Example predictions in plain words">
              <div className="space-y-3">
                {w.examples.map((ex: any) => (
                  <div key={ex.kind} className="rounded-lg border border-slate-200 p-2 text-sm">
                    <div className="flex justify-between text-xs font-semibold uppercase text-slate-500">
                      <span>{ex.kind.replace("_", " ")}</span>
                      <span>
                        {ex.date} · {ex.agency}
                      </span>
                    </div>
                    <div>
                      Predicted <b>{Math.round(ex.probability * 100)}%</b>; final size <b>{ex.final_size_ha.toLocaleString()} ha</b>
                    </div>
                    <ul className="ml-4 list-disc text-xs text-slate-600">
                      {ex.reasons.map((r: any) => (
                        <li key={r.feature}>{r.text}</li>
                      ))}
                    </ul>
                  </div>
                ))}
              </div>
            </Card>
          </div>

          <Card title="Error analysis: where the model misses escapes (test)">
            <p className="mb-2 text-sm text-slate-700">
              Missed {w.error_analysis.missed_escapes} of {w.error_analysis.missed_escapes + w.error_analysis.caught_escapes} escaping fires.
            </p>
            <div className="grid gap-4 md:grid-cols-3">
              <RecallTable title="Recall by cause" rows={w.error_analysis.recall_by_cause} k="cause" />
              <RecallTable title="Recall by distance to community" rows={w.error_analysis.recall_by_distance_km} k="dist_band" />
              <RecallTable title="Recall by agency" rows={w.error_analysis.recall_by_agency} k="src_agency" />
            </div>
          </Card>
        </>
      )}

      {flood && (
        <Card title="Flood model (48 h)">
          <p className="text-sm text-slate-700">
            Test recall {f3(flood.results.xgboost.test.recall)} · precision {f3(flood.results.xgboost.test.precision)} · PR-AUC {f3(flood.results.xgboost.test.pr_auc)} vs
            baseline ({flood.results.baseline_margin_rule.rule}) PR-AUC {f3(flood.results.baseline_margin_rule.test.pr_auc)}.
          </p>
        </Card>
      )}

      <Card title="Agent evaluation (fixed question set)">
        {!agent ? (
          <p className="text-sm text-slate-500">Run: python -m scripts.eval_agent</p>
        ) : (
          <div className="space-y-2 text-sm">
            <div className="grid grid-cols-3 gap-2 text-center">
              <Big label="Answers correct" value={`${agent.correct}/${agent.total}`} />
              <Big label="Right tool chosen" value={`${Math.round(agent.tool_accuracy * 100)}%`} />
              <Big label="Prompt" value={agent.prompt_version} />
            </div>
            {agent.by_version && (
              <table className="w-full text-xs">
                <thead className="text-left text-slate-500">
                  <tr>
                    <th>Prompt version</th>
                    <th>Correct</th>
                    <th>Tool accuracy</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(agent.by_version).map(([v, r]: any) => (
                    <tr key={v} className="border-t border-slate-100">
                      <td className="py-1">{v}</td>
                      <td>
                        {r.correct}/{r.total}
                      </td>
                      <td>{Math.round(r.tool_accuracy * 100)}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            )}
          </div>
        )}
      </Card>
    </div>
  );
}

function Big({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg bg-slate-50 p-2">
      <div className="text-xl font-bold">{value}</div>
      <div className="text-xs text-slate-500">{label}</div>
    </div>
  );
}

function Confusion({ c }: { c: { tn: number; fp: number; fn: number; tp: number } }) {
  const cell = (v: number, label: string, cls: string) => (
    <div className={`rounded-lg p-3 text-center ${cls}`}>
      <div className="text-2xl font-bold">{v.toLocaleString()}</div>
      <div className="text-xs">{label}</div>
    </div>
  );
  return (
    <div className="grid grid-cols-[auto_1fr_1fr] items-center gap-2 text-sm">
      <div />
      <div className="text-center text-xs text-slate-500">Predicted contained</div>
      <div className="text-center text-xs text-slate-500">Predicted escape</div>
      <div className="text-xs text-slate-500">Actually contained</div>
      {cell(c.tn, "true negative", "bg-slate-100")}
      {cell(c.fp, "false alarm", "bg-amber-100")}
      <div className="text-xs text-slate-500">Actually escaped</div>
      {cell(c.fn, "missed escape (worst)", "bg-red-100")}
      {cell(c.tp, "caught escape", "bg-emerald-100")}
    </div>
  );
}

function RecallTable({ title, rows, k }: { title: string; rows: any[]; k: string }) {
  return (
    <div>
      <div className="mb-1 text-xs font-semibold uppercase text-slate-500">{title}</div>
      <table className="w-full text-xs">
        <tbody>
          {rows.map((r) => (
            <tr key={String(r[k])} className="border-t border-slate-100">
              <td className="py-1">{String(r[k])}</td>
              <td className="text-right">{r.count} fires</td>
              <td className={`text-right font-semibold ${r.recall < 0.7 ? "text-red-700" : ""}`}>{(r.recall * 100).toFixed(0)}%</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
