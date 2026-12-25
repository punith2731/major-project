import React, { useState, useEffect } from 'react';
import {
  LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Legend
} from 'recharts';
import {
  KpiCard, SectionCard, LoadingState, EmptyState, ErrorAlert, LIGHT_TOOLTIP_STYLE
} from '../components/UiPrimitives';
import { api } from '../services/api';

export default function PerformanceAnalyticsPage({ simulationState }) {
  const [modelMetrics, setModelMetrics] = useState(null);
  const [benchmarkData, setBenchmarkData] = useState(null);
  const [pubData, setPubData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState('');

  useEffect(() => {
    let cancelled = false;
    async function loadAnalytics() {
      setLoading(true);
      setErrorMsg('');
      try {
        const [mm, perf, pub] = await Promise.all([
          api.getModelMetrics(),
          api.getPerformanceBenchmark(),
          api.getPublicationExperiments().catch(() => null),
        ]);
        if (!cancelled) {
          setModelMetrics(mm);
          setBenchmarkData(perf);
          setPubData(pub);
        }
      } catch (err) {
        if (!cancelled) setErrorMsg(`Analytics load error: ${err.message}`);
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    loadAnalytics();
    return () => { cancelled = true; };
  }, []);

  const summary = simulationState?.summary_metrics || {};
  const metricsHistory = simulationState?.metrics_history || [];

  const taskBreakdown = [
    { status: 'Completed', count: summary.completed_tasks ?? 0 },
    { status: 'Running', count: summary.running_tasks ?? 0 },
    { status: 'Queued', count: summary.queued_tasks ?? 0 },
    { status: 'Deadline Missed', count: summary.deadline_missed_tasks ?? 0 },
    { status: 'Rejected', count: summary.total_rejected ?? 0 },
  ];

  const predictionComparison = modelMetrics && !modelMetrics.error
    ? Object.entries(modelMetrics).map(([name, m]) => ({
        model: name.replace(/_/g, ' '),
        cpu_mae: m.targets?.CPU_Utilization?.MAE ?? 0,
        mem_mae: m.targets?.Memory_Utilization?.MAE ?? 0,
        r2_pct: Number(((m.normalized?.R2 ?? m.overall?.R2 ?? 0) * 100).toFixed(1)),
      }))
    : [];

  const tpsBenchmark = benchmarkData?.Transformer_Predictive_Scheduler;
  const transformerMetrics = modelMetrics?.Transformer;

  return (
    <div className="space-y-6">
      <ErrorAlert message={errorMsg} onDismiss={() => setErrorMsg('')} />

      {/* Top Summary KPIs */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <KpiCard
          label="Live Allocated / Total Tasks"
          value={`${summary.total_allocated ?? 0} / ${summary.total_tasks_generated ?? 0}`}
          subtitle={`Success rate: ${summary.allocation_success_rate ?? 'N/A'}%`}
          accent="blue"
        />
        <KpiCard
          label="Live Deadline Violations"
          value={summary.deadline_missed_tasks ?? 0}
          subtitle={`Miss rate: ${summary.deadline_miss_rate ?? 'N/A'}%`}
          accent={(summary.deadline_missed_tasks ?? 0) > 0 ? 'amber' : 'green'}
        />
        <KpiCard
          label="Transformer Test Accuracy (R²)"
          value={transformerMetrics?.normalized?.R2 ?? 'N/A'}
          subtitle={`CPU MAE: ${transformerMetrics?.targets?.CPU_Utilization?.MAE ?? 'N/A'}% · Mem MAE: ${transformerMetrics?.targets?.Memory_Utilization?.MAE ?? 'N/A'}%`}
          accent="green"
        />
        <KpiCard
          label="Benchmark TPS Completion"
          value={tpsBenchmark ? `${tpsBenchmark.completed_rate_pct}%` : 'N/A'}
          subtitle={tpsBenchmark ? `Avg latency: ${tpsBenchmark.avg_completion_time_ms} ms` : 'Awaiting benchmark'}
          accent="navy"
        />
      </div>

      {loading ? (
        <LoadingState message="Loading performance analytics..." />
      ) : (
        <>
          {/* Row 1: Resource Utilization Trends & Task Allocation Breakdown */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <SectionCard
              title="Resource Utilization Trends"
              subtitle="Live simulation CPU and Memory percentages across simulation steps"
            >
              <div className="h-64">
                {metricsHistory.length === 0 ? (
                  <EmptyState message="Run simulation steps on Overview or Simulation page to populate trend lines." />
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={metricsHistory}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="step" stroke="#64748b" tick={{ fontSize: 11 }} />
                      <YAxis stroke="#64748b" tick={{ fontSize: 11 }} domain={[0, 100]} unit="%" />
                      <Tooltip contentStyle={LIGHT_TOOLTIP_STYLE} />
                      <Legend wrapperStyle={{ fontSize: '12px' }} />
                      <Line type="monotone" dataKey="avg_cpu_utilization" name="Avg CPU %" stroke="#2563eb" strokeWidth={2} dot={false} />
                      <Line type="monotone" dataKey="avg_memory_utilization" name="Avg Memory %" stroke="#0f2942" strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                )}
              </div>
            </SectionCard>

            <SectionCard
              title="Task Allocation & Deadline Violation Breakdown"
              subtitle="Distribution of live simulated tasks by final/active lifecycle status"
            >
              <div className="h-64">
                {(summary.total_tasks_generated ?? 0) === 0 ? (
                  <EmptyState message="No simulated tasks recorded yet." />
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={taskBreakdown}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="status" stroke="#64748b" tick={{ fontSize: 11 }} />
                      <YAxis stroke="#64748b" tick={{ fontSize: 11 }} allowDecimals={false} />
                      <Tooltip contentStyle={LIGHT_TOOLTIP_STYLE} />
                      <Bar dataKey="count" name="Task Count" fill="#2563eb" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                )}
              </div>
            </SectionCard>
          </div>

          {/* Row 2: Prediction Performance & 5-Seed Algorithm Summary */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <SectionCard
              title="Prediction Model Performance (Test Set)"
              subtitle="Lower CPU/Memory MAE and higher R² reflect stronger forecasting"
            >
              <div className="h-64">
                {predictionComparison.length === 0 ? (
                  <EmptyState message="Prediction benchmark metrics unavailable." />
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={predictionComparison}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="model" stroke="#64748b" tick={{ fontSize: 11 }} />
                      <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                      <Tooltip contentStyle={LIGHT_TOOLTIP_STYLE} />
                      <Legend wrapperStyle={{ fontSize: '12px' }} />
                      <Bar dataKey="cpu_mae" name="CPU MAE (%)" fill="#2563eb" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="mem_mae" name="Memory MAE (%)" fill="#059669" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="r2_pct" name="Norm R² (%)" fill="#0f2942" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                )}
              </div>
            </SectionCard>

            <SectionCard
              title="Multi-Seed Statistical Evaluation Summary"
              subtitle="Aggregated 5-seed results from /api/publication-experiments"
            >
              {pubData?.multi_seed_ablation ? (
                <div className="overflow-x-auto border border-slate-200 rounded-lg">
                  <table className="w-full text-left text-xs border-collapse tabular-nums">
                    <thead>
                      <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                        <th className="py-2.5 px-3">Scheduler</th>
                        <th className="py-2.5 px-3 text-right">Completion %</th>
                        <th className="py-2.5 px-3 text-right">Overload %</th>
                        <th className="py-2.5 px-3 text-right">Latency</th>
                        <th className="py-2.5 px-3 text-right">p vs TPS</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {Object.entries(pubData.multi_seed_ablation).map(([key, item]) => {
                        const m = item.metrics;
                        const p = item.paired_ttest_p_vs_tps?.completed_rate_pct;
                        return (
                          <tr key={key} className={key === 'Transformer_Predictive_Scheduler' ? 'bg-blue-50/70 font-medium' : 'hover:bg-slate-50'}>
                            <td className="py-2.5 px-3 text-slate-900">{item.label}</td>
                            <td className="py-2.5 px-3 text-right text-emerald-700 font-semibold">
                              {m.completed_rate_pct.mean.toFixed(2)} ± {m.completed_rate_pct.std.toFixed(2)}%
                            </td>
                            <td className="py-2.5 px-3 text-right text-amber-700">
                              {m.server_overload_rate_pct.mean.toFixed(2)}%
                            </td>
                            <td className="py-2.5 px-3 text-right text-slate-700">
                              {m.avg_completion_time_ms.mean.toFixed(2)} ms
                            </td>
                            <td className="py-2.5 px-3 text-right text-slate-600">
                              {p === undefined ? '—' : p < 0.001 ? '<0.001' : p.toFixed(4)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <EmptyState message="Multi-seed evaluation endpoint (/api/publication-experiments) unavailable." />
              )}
            </SectionCard>
          </div>
        </>
      )}
    </div>
  );
}
