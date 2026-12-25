import React, { useState, useEffect } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Legend
} from 'recharts';
import {
  SectionCard, LoadingState, EmptyState, ErrorAlert, LIGHT_TOOLTIP_STYLE
} from '../components/UiPrimitives';
import { api } from '../services/api';

const ALGO_ORDER = [
  { key: 'Transformer_Predictive_Scheduler', label: 'Transformer Predictive Scheduler', proposed: true },
  { key: 'Round_Robin', label: 'Round Robin', proposed: false },
  { key: 'First_Fit', label: 'First Fit', proposed: false },
  { key: 'Least_Loaded', label: 'Least Loaded', proposed: false },
];

export default function AlgorithmComparisonPage() {
  const [benchmarkData, setBenchmarkData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [running, setRunning] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');

  const loadData = async () => {
    setLoading(true);
    setErrorMsg('');
    try {
      const res = await api.getPerformanceBenchmark();
      if (res.error) {
        setErrorMsg(res.error);
      } else {
        setBenchmarkData(res);
      }
    } catch (err) {
      setErrorMsg(`Failed to load algorithm comparison: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadData();
  }, []);

  const handleRunBenchmark = async () => {
    setRunning(true);
    setErrorMsg('');
    try {
      const res = await api.runPerformanceBenchmark();
      setBenchmarkData(res);
    } catch (err) {
      setErrorMsg(`Failed to run benchmark: ${err.message}`);
    } finally {
      setRunning(false);
    }
  };

  const rows = benchmarkData
    ? ALGO_ORDER.filter((a) => benchmarkData[a.key]).map((a) => ({
        ...a,
        ...benchmarkData[a.key],
      }))
    : [];

  return (
    <div className="space-y-6">
      <SectionCard
        title="Scheduling Algorithm Comparison"
        subtitle="Direct comparison of Transformer Predictive Scheduler, Round Robin, First Fit, and Least Loaded using identical 500-task traces and server capacities."
        right={
          <button
            type="button"
            onClick={handleRunBenchmark}
            disabled={running}
            className="px-4 py-2 rounded-lg bg-[#0f2942] hover:bg-[#173b5e] text-white text-xs font-medium transition-colors cursor-pointer disabled:opacity-50"
          >
            {running ? 'Running Benchmark...' : 'Re-Run Evaluation'}
          </button>
        }
      >
        <ErrorAlert message={errorMsg} onDismiss={() => setErrorMsg('')} />

        {loading ? (
          <LoadingState message="Loading evaluated algorithm metrics..." />
        ) : rows.length === 0 ? (
          <EmptyState message="No benchmark evaluation results available from /api/performance." />
        ) : (
          <div className="space-y-6 mt-2">
            {/* Comparison Table */}
            <div className="overflow-x-auto border border-slate-200 rounded-lg">
              <table className="w-full text-left text-xs border-collapse tabular-nums">
                <thead>
                  <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                    <th className="py-3 px-4">Algorithm</th>
                    <th className="py-3 px-4 text-right">Avg CPU Util</th>
                    <th className="py-3 px-4 text-right">Avg Memory Util</th>
                    <th className="py-3 px-4 text-right">Avg Latency</th>
                    <th className="py-3 px-4 text-right">Deadline Miss Rate</th>
                    <th className="py-3 px-4 text-right">Allocation Success Rate</th>
                    <th className="py-3 px-4 text-right">On-Time Completion</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-200">
                  {rows.map((r) => (
                    <tr key={r.key} className={r.proposed ? 'bg-blue-50/70 font-medium' : 'hover:bg-slate-50'}>
                      <td className="py-3 px-4 text-slate-900">
                        {r.label}
                        {r.proposed && (
                          <span className="ml-2 px-2 py-0.5 text-[10px] font-semibold rounded-full bg-blue-100 text-blue-800">
                            Proposed
                          </span>
                        )}
                      </td>
                      <td className="py-3 px-4 text-right text-slate-700">{r.avg_cpu_utilization_pct}%</td>
                      <td className="py-3 px-4 text-right text-slate-700">{r.avg_memory_utilization_pct}%</td>
                      <td className="py-3 px-4 text-right font-semibold text-slate-900">{r.avg_completion_time_ms} ms</td>
                      <td className="py-3 px-4 text-right font-semibold text-red-700">{r.deadline_miss_rate_pct}%</td>
                      <td className="py-3 px-4 text-right text-slate-700">{r.success_rate_pct}%</td>
                      <td className="py-3 px-4 text-right font-semibold text-emerald-700">{r.completed_rate_pct}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>

            {/* Two Clear Charts */}
            <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
              <div className="enterprise-subcard p-4">
                <h3 className="text-xs font-semibold text-slate-900 mb-1">
                  Allocation, Completion &amp; Deadline Miss Rates (%)
                </h3>
                <p className="text-[11px] text-slate-500 mb-3">
                  Higher allocation/completion and lower deadline miss indicate better SLA compliance
                </p>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={rows}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="label" stroke="#64748b" tick={{ fontSize: 10 }} interval={0} angle={-10} textAnchor="end" height={45} />
                      <YAxis stroke="#64748b" tick={{ fontSize: 11 }} domain={[0, 100]} unit="%" />
                      <Tooltip contentStyle={LIGHT_TOOLTIP_STYLE} />
                      <Legend wrapperStyle={{ fontSize: '11px' }} />
                      <Bar dataKey="success_rate_pct" name="Allocation Success %" fill="#2563eb" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="completed_rate_pct" name="On-Time Completion %" fill="#059669" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="deadline_miss_rate_pct" name="Deadline Miss %" fill="#dc2626" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="enterprise-subcard p-4">
                <h3 className="text-xs font-semibold text-slate-900 mb-1">
                  Resource Utilization (%) &amp; Average Latency (ms)
                </h3>
                <p className="text-[11px] text-slate-500 mb-3">
                  Comparison of mean CPU/Memory utilization and end-to-end completion delay
                </p>
                <div className="h-64">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={rows}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="label" stroke="#64748b" tick={{ fontSize: 10 }} interval={0} angle={-10} textAnchor="end" height={45} />
                      <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                      <Tooltip contentStyle={LIGHT_TOOLTIP_STYLE} />
                      <Legend wrapperStyle={{ fontSize: '11px' }} />
                      <Bar dataKey="avg_cpu_utilization_pct" name="Avg CPU %" fill="#0f2942" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="avg_memory_utilization_pct" name="Avg Memory %" fill="#64748b" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="avg_completion_time_ms" name="Avg Latency (ms)" fill="#d97706" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </div>
          </div>
        )}
      </SectionCard>
    </div>
  );
}
