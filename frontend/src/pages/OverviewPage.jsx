import React from 'react';
import {
  AreaChart, Area, BarChart, Bar, LineChart, Line, XAxis, YAxis,
  CartesianGrid, Tooltip, ResponsiveContainer, Legend, ReferenceLine
} from 'recharts';
import {
  KpiCard, SectionCard, StatusBadge, ProgressBar, EmptyState, LIGHT_TOOLTIP_STYLE
} from '../components/UiPrimitives';

export default function OverviewPage({ simulationState, onStepSimulation, onNavigate }) {
  const summary = simulationState?.summary_metrics || {};
  const servers = simulationState?.edge_servers || [];
  const metricsHistory = simulationState?.metrics_history || [];

  const activeTasks = (summary.running_tasks ?? 0) + (summary.queued_tasks ?? 0);
  const missRateText =
    summary.deadline_miss_rate === null || summary.deadline_miss_rate === undefined
      ? 'N/A'
      : `${summary.deadline_miss_rate}%`;
  const allocSuccessText =
    summary.allocation_success_rate === null || summary.allocation_success_rate === undefined
      ? 'N/A'
      : `${summary.allocation_success_rate}%`;

  const incomingSeries = metricsHistory.map((m, idx) => {
    const prevTotal = idx > 0 ? metricsHistory[idx - 1].total_tasks : 0;
    return {
      step: `Step ${m.step}`,
      incoming_this_step: Math.max(0, (m.total_tasks ?? 0) - prevTotal),
      cumulative_tasks: m.total_tasks ?? 0,
      allocated_tasks: m.allocated_tasks ?? 0,
    };
  });

  const serverDistribution = servers.map((s) => ({
    server_id: s.server_id,
    cpu: Number(s.cpu_utilization ?? 0),
    memory: Number(s.memory_utilization ?? 0),
    predicted_cpu: Number(s.predicted_cpu ?? 0),
  }));

  return (
    <div className="space-y-6">
      {/* Evaluator Intro Banner */}
      <div className="enterprise-card p-5 bg-white border-l-4 border-l-blue-600 flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div className="space-y-1">
          <div className="inline-flex items-center gap-2 text-xs font-semibold text-blue-700 uppercase tracking-wide">
            <span className="w-2 h-2 rounded-full bg-blue-600" />
            6G Multi-Access Edge Computing Platform
          </div>
          <h1 className="text-base font-semibold text-slate-900">
            Transformer-Based Predictive Resource Scheduling
          </h1>
          <p className="text-sm text-slate-600">
            Our AI-powered scheduling system predicts future server workloads and allocates incoming tasks to suitable edge servers.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => onStepSimulation(2)}
            className="px-3.5 py-2 rounded-lg bg-[#0f2942] hover:bg-[#173b5e] text-white text-xs font-medium transition-colors cursor-pointer"
          >
            Run Simulation Step (+2 Tasks)
          </button>
          <button
            type="button"
            onClick={() => onNavigate('prediction')}
            className="px-3.5 py-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-slate-700 text-xs font-medium transition-colors cursor-pointer"
          >
            View AI Forecast
          </button>
        </div>
      </div>

      {/* 6 Summary KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6 gap-4">
        <KpiCard
          label="Total Edge Servers"
          value={summary.total_servers ?? servers.length}
          subtitle="Heterogeneous MEC nodes"
          badge="Online"
          accent="green"
        />
        <KpiCard
          label="Active Tasks"
          value={activeTasks}
          subtitle={`${summary.running_tasks ?? 0} running · ${summary.queued_tasks ?? 0} queued`}
          badge="Live"
          accent="blue"
        />
        <KpiCard
          label="CPU Utilization"
          value={`${summary.avg_cpu_utilization ?? 0}%`}
          subtitle="Fleet-wide average"
          accent={(summary.avg_cpu_utilization ?? 0) >= 85 ? 'red' : 'blue'}
        />
        <KpiCard
          label="Memory Utilization"
          value={`${summary.avg_memory_utilization ?? 0}%`}
          subtitle="Fleet-wide average"
          accent="navy"
        />
        <KpiCard
          label="Successful Task Allocations"
          value={summary.total_allocated ?? 0}
          subtitle={`Admission rate: ${allocSuccessText}`}
          badge="Allocated"
          accent="green"
        />
        <KpiCard
          label="Deadline Miss Rate"
          value={missRateText}
          subtitle={`${summary.deadline_missed_tasks ?? 0} missed · ${summary.completed_tasks ?? 0} on time`}
          accent={
            summary.deadline_miss_rate !== null && summary.deadline_miss_rate > 25
              ? 'amber'
              : 'navy'
          }
        />
      </div>

      {/* 4 Core Visualizations */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
        {/* 1. CPU Utilization Over Time */}
        <SectionCard
          title="CPU Utilization Over Time"
          subtitle="Average compute utilization (%) across all edge servers"
          right={<span className="text-xs text-slate-500 tabular-nums">{metricsHistory.length} steps</span>}
        >
          <div className="h-60">
            {metricsHistory.length === 0 ? (
              <EmptyState message='No simulation steps yet. Click "Run Simulation Step (+2 Tasks)" above to generate live telemetry.' />
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={metricsHistory}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="step" stroke="#64748b" tick={{ fontSize: 11 }} />
                  <YAxis stroke="#64748b" tick={{ fontSize: 11 }} domain={[0, 100]} unit="%" />
                  <Tooltip contentStyle={LIGHT_TOOLTIP_STYLE} />
                  <ReferenceLine y={85} stroke="#dc2626" strokeDasharray="4 4" label={{ value: '85% Threshold', fill: '#dc2626', fontSize: 10 }} />
                  <Area
                    type="monotone"
                    dataKey="avg_cpu_utilization"
                    name="CPU Utilization (%)"
                    stroke="#2563eb"
                    strokeWidth={2}
                    fill="#2563eb"
                    fillOpacity={0.12}
                    dot={false}
                  />
                </AreaChart>
              </ResponsiveContainer>
            )}
          </div>
        </SectionCard>

        {/* 2. Memory Utilization Over Time */}
        <SectionCard
          title="Memory Utilization Over Time"
          subtitle="Average RAM consumption (%) across the edge cluster"
          right={<span className="text-xs text-slate-500 tabular-nums">{metricsHistory.length} steps</span>}
        >
          <div className="h-60">
            {metricsHistory.length === 0 ? (
              <EmptyState message="Memory telemetry will populate once simulation steps begin." />
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart data={metricsHistory}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="step" stroke="#64748b" tick={{ fontSize: 11 }} />
                  <YAxis stroke="#64748b" tick={{ fontSize: 11 }} domain={[0, 100]} unit="%" />
                  <Tooltip contentStyle={LIGHT_TOOLTIP_STYLE} />
                  <Area
                    type="monotone"
                    dataKey="avg_memory_utilization"
                    name="Memory Utilization (%)"
                    stroke="#0f2942"
                    strokeWidth={2}
                    fill="#0f2942"
                    fillOpacity={0.10}
                    dot={false}
                  />
                </AreaChart>
              </ResponsiveContainer>
            )}
          </div>
        </SectionCard>

        {/* 3. Incoming Tasks Over Time */}
        <SectionCard
          title="Incoming Tasks Over Time"
          subtitle="Cumulative incoming tasks and successful allocations per step"
        >
          <div className="h-60">
            {incomingSeries.length === 0 ? (
              <EmptyState message="Incoming task arrival counts appear here after the first simulation step." />
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={incomingSeries}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="step" stroke="#64748b" tick={{ fontSize: 11 }} />
                  <YAxis stroke="#64748b" tick={{ fontSize: 11 }} />
                  <Tooltip contentStyle={LIGHT_TOOLTIP_STYLE} />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Line type="monotone" dataKey="cumulative_tasks" name="Total Incoming Tasks" stroke="#2563eb" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="allocated_tasks" name="Allocated Tasks" stroke="#059669" strokeWidth={2} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </SectionCard>

        {/* 4. Server Workload Distribution */}
        <SectionCard
          title="Server Workload Distribution"
          subtitle="Current CPU, Memory, and Transformer Predicted CPU across each edge node"
        >
          <div className="h-60">
            {serverDistribution.length === 0 ? (
              <EmptyState message="No edge server metrics available." />
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={serverDistribution}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="server_id" stroke="#64748b" tick={{ fontSize: 11 }} />
                  <YAxis stroke="#64748b" tick={{ fontSize: 11 }} domain={[0, 100]} unit="%" />
                  <Tooltip contentStyle={LIGHT_TOOLTIP_STYLE} />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <Bar dataKey="cpu" name="Current CPU %" fill="#2563eb" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="predicted_cpu" name="Predicted CPU %" fill="#0f2942" radius={[4, 4, 0, 0]} />
                  <Bar dataKey="memory" name="Memory %" fill="#94a3b8" radius={[4, 4, 0, 0]} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </SectionCard>
      </div>

      {/* System Status Section */}
      <SectionCard
        title="System Status"
        subtitle="Operational status and live utilization of each edge computing server"
        right={
          <button
            type="button"
            onClick={() => onNavigate('servers')}
            className="text-xs font-medium text-blue-600 hover:text-blue-800 cursor-pointer"
          >
            Inspect All Servers →
          </button>
        }
      >
        {servers.length === 0 ? (
          <EmptyState message="No edge servers returned by backend." />
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-5 gap-4">
            {servers.map((srv) => (
              <div key={srv.server_id} className="enterprise-subcard p-4 space-y-3">
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="text-sm font-semibold text-slate-900">{srv.server_id}</div>
                    <div className="text-xs text-slate-500">{srv.name}</div>
                  </div>
                  <StatusBadge status={srv.status === 'CRITICAL' ? 'CRITICAL' : 'ACTIVE'} />
                </div>

                <ProgressBar label="CPU Load" valuePct={srv.cpu_utilization} />
                <ProgressBar label="Memory" valuePct={srv.memory_utilization} />

                <div className="pt-2 border-t border-slate-200 flex items-center justify-between text-xs text-slate-600 tabular-nums">
                  <span>Active: <strong className="text-slate-900">{srv.active_tasks_count}</strong></span>
                  <span>Queue: <strong className="text-slate-900">{srv.queue_length}</strong></span>
                  <span>{srv.base_latency_ms} ms</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </SectionCard>
    </div>
  );
}
