import React, { useState, useEffect } from 'react';
import {
  KpiCard, SectionCard, LoadingState, EmptyState, ErrorAlert
} from '../components/UiPrimitives';
import { api } from '../services/api';

const FEATURE_DESCRIPTIONS = {
  Timestamp: 'Chronological observation timestamp (YYYY-MM-DD HH:MM:SS)',
  Edge_Server_ID: 'Target edge server identifier (ES_1 – ES_5)',
  CPU_Utilization: 'Compute utilization percentage (%)',
  Memory_Utilization: 'RAM consumption percentage (%)',
  Network_Bandwidth_Usage: 'Active backhaul bandwidth throughput (Mbps)',
  Incoming_Task_Count: 'Tasks arriving during the sampling interval',
  Average_Task_Processing_Time: 'Mean task execution time (ms)',
  Queue_Length: 'Buffered tasks awaiting execution',
  Available_CPU_Capacity: 'Remaining free CPU cores',
  Available_Memory_Capacity: 'Remaining free RAM (GB)',
  Network_Latency: 'Measured end-to-end propagation + queuing latency (ms)',
  Workload_Level: 'Categorical load tier (Low / Normal / High / Critical)',
};

export default function DatasetInfoPage() {
  const [serverFilter, setServerFilter] = useState('ALL');
  const [workloadRes, setWorkloadRes] = useState(null);
  const [chartMeta, setChartMeta] = useState(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState('');

  useEffect(() => {
    let cancelled = false;
    async function fetchDataset() {
      setLoading(true);
      setErrorMsg('');
      try {
        const [wl, ch] = await Promise.all([
          api.getWorkload(serverFilter === 'ALL' ? null : serverFilter, 250),
          api.getPredictionChart(serverFilter === 'ALL' ? 'ES_1' : serverFilter, 30).catch(() => null),
        ]);
        if (!cancelled) {
          setWorkloadRes(wl);
          setChartMeta(ch);
        }
      } catch (err) {
        if (!cancelled) setErrorMsg(`Failed to load dataset records from /api/workload: ${err.message}`);
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    fetchDataset();
    return () => { cancelled = true; };
  }, [serverFilter]);

  const records = workloadRes?.records || [];
  const features = records.length > 0 ? Object.keys(records[0]) : [];
  const uniqueServers = Array.from(new Set(records.map((r) => r.Edge_Server_ID).filter(Boolean))).sort();

  const computedInterval = (() => {
    if (records.length < 2) return 'Unavailable';
    const targetSrv = uniqueServers[0];
    const sameSrv = records.filter((r) => !targetSrv || r.Edge_Server_ID === targetSrv);
    if (sameSrv.length < 2) return 'Unavailable';
    const t0 = new Date(sameSrv[0].Timestamp.replace(' ', 'T'));
    const t1 = new Date(sameSrv[1].Timestamp.replace(' ', 'T'));
    const diffMin = Math.round(Math.abs(t1 - t0) / 60000);
    return Number.isFinite(diffMin) && diffMin > 0 ? `${diffMin} minutes` : 'Unavailable';
  })();

  const forecastHorizonSteps = chartMeta?.forecast?.length ?? 0;

  return (
    <div className="space-y-6">
      {/* Honest API Scope Callout */}
      <div className="rounded-lg border border-blue-200 bg-blue-50/60 px-4 py-3 text-xs text-slate-700">
        <strong className="text-slate-900">Backend Telemetry Source:</strong> Metrics and rows below are queried live from{' '}
        <code className="bg-white px-1.5 py-0.5 rounded border border-blue-200 text-blue-800">GET /api/workload</code> (which caps responses at up to 500 recent records per request). No dedicated total-archive or MySQL metadata endpoint is exposed in the backend API, so only live API-verified fields are displayed.
      </div>

      <ErrorAlert message={errorMsg} onDismiss={() => setErrorMsg('')} />

      {loading ? (
        <LoadingState message="Fetching live workload dataset sample from backend..." />
      ) : (
        <>
          {/* Dataset Overview Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <KpiCard
              label="Dataset Source"
              value="MEC Time-Series"
              subtitle="Served via GET /api/workload"
              accent="navy"
            />
            <KpiCard
              label="Records Fetched (API Window)"
              value={workloadRes?.count ?? records.length}
              subtitle="API max limit: 500 recent rows"
              accent="blue"
            />
            <KpiCard
              label="Servers Observed"
              value={uniqueServers.length}
              subtitle={uniqueServers.join(', ') || 'None'}
              accent="green"
            />
            <KpiCard
              label="Sampling Time Interval"
              value={computedInterval}
              subtitle={`${features.length} attributes per record`}
              accent="navy"
            />
          </div>

          {/* Available Features & Preprocessing Info */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <SectionCard
              title="Available Dataset Features"
              subtitle="Schema dynamically inspected from live /api/workload records"
            >
              {features.length === 0 ? (
                <EmptyState message="No records available to inspect schema." />
              ) : (
                <div className="overflow-x-auto border border-slate-200 rounded-lg max-h-72 overflow-y-auto">
                  <table className="w-full text-left text-xs border-collapse">
                    <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                      <tr>
                        <th className="py-2 px-3">Feature Column</th>
                        <th className="py-2 px-3">Description</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {features.map((feat) => (
                        <tr key={feat} className="hover:bg-slate-50">
                          <td className="py-2 px-3 font-medium text-slate-900">{feat}</td>
                          <td className="py-2 px-3 text-slate-600">
                            {FEATURE_DESCRIPTIONS[feat] || 'Telemetry attribute'}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </SectionCard>

            <SectionCard
              title="Dataset Preprocessing Information"
              subtitle="Time-series preparation & forecasting configuration observed from active endpoints"
            >
              <div className="space-y-3 text-xs">
                <div className="enterprise-subcard p-3.5 flex items-center justify-between">
                  <span className="text-slate-600">Prediction Horizon Returned</span>
                  <span className="font-semibold text-slate-900">
                    {forecastHorizonSteps > 0 ? `${forecastHorizonSteps} future steps` : 'Unavailable'}
                  </span>
                </div>
                <div className="enterprise-subcard p-3.5 flex items-center justify-between">
                  <span className="text-slate-600">Historical Backtest Window</span>
                  <span className="font-semibold text-slate-900">
                    {chartMeta?.historical ? `${chartMeta.historical.length} steps inspected` : 'Unavailable'}
                  </span>
                </div>
                <div className="enterprise-subcard p-3.5 flex items-center justify-between">
                  <span className="text-slate-600">Evaluated Rolling Points</span>
                  <span className="font-semibold text-slate-900">
                    {chartMeta?.live_metrics?.evaluated_points ?? 'Unavailable'}
                  </span>
                </div>
                <div className="enterprise-subcard p-3.5 text-slate-600 leading-relaxed">
                  <strong className="text-slate-900 block mb-1">Chronological Windowing &amp; Scaling</strong>
                  Records are ordered chronologically per server (<code className="text-blue-700">Timestamp, Edge_Server_ID</code>) to prevent future-data leakage during sliding-window inference. Full raw CSV counts, split ratios, and scaler bounds are not exposed as a separate FastAPI endpoint.
                </div>
              </div>
            </SectionCard>
          </div>

          {/* Sample Dataset Table */}
          <SectionCard
            title="Sample Dataset Records"
            subtitle="Live telemetry rows returned from GET /api/workload"
            right={
              <select
                aria-label="Filter sample records by server"
                value={serverFilter}
                onChange={(e) => setServerFilter(e.target.value)}
                className="bg-white border border-slate-300 text-slate-700 rounded-lg px-3 py-1.5 text-xs"
              >
                <option value="ALL">All Servers</option>
                {['ES_1', 'ES_2', 'ES_3', 'ES_4', 'ES_5'].map((sid) => (
                  <option key={sid} value={sid}>{sid}</option>
                ))}
              </select>
            }
          >
            {records.length === 0 ? (
              <EmptyState message="No dataset rows returned." />
            ) : (
              <div className="overflow-x-auto border border-slate-200 rounded-lg">
                <table className="w-full text-left text-xs border-collapse tabular-nums">
                  <thead>
                    <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                      <th className="py-2.5 px-3">Timestamp</th>
                      <th className="py-2.5 px-3">Server</th>
                      <th className="py-2.5 px-3 text-right">CPU %</th>
                      <th className="py-2.5 px-3 text-right">Memory %</th>
                      <th className="py-2.5 px-3 text-right">Bandwidth</th>
                      <th className="py-2.5 px-3 text-right">Tasks</th>
                      <th className="py-2.5 px-3 text-right">Queue</th>
                      <th className="py-2.5 px-3 text-right">Latency</th>
                      <th className="py-2.5 px-3">Level</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-200">
                    {records.slice(-20).reverse().map((row, idx) => (
                      <tr key={`${row.Timestamp}-${row.Edge_Server_ID}-${idx}`} className="hover:bg-slate-50">
                        <td className="py-2 px-3 text-slate-700 whitespace-nowrap">{row.Timestamp}</td>
                        <td className="py-2 px-3 font-semibold text-slate-900">{row.Edge_Server_ID}</td>
                        <td className="py-2 px-3 text-right text-blue-700 font-medium">{row.CPU_Utilization}%</td>
                        <td className="py-2 px-3 text-right text-slate-700">{row.Memory_Utilization}%</td>
                        <td className="py-2 px-3 text-right text-slate-700">{row.Network_Bandwidth_Usage} Mbps</td>
                        <td className="py-2 px-3 text-right text-slate-700">{row.Incoming_Task_Count}</td>
                        <td className="py-2 px-3 text-right text-slate-700">{row.Queue_Length}</td>
                        <td className="py-2 px-3 text-right text-slate-700">{row.Network_Latency} ms</td>
                        <td className="py-2 px-3 text-slate-700">{row.Workload_Level}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </SectionCard>
        </>
      )}
    </div>
  );
}
