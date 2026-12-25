import React, { useState } from 'react';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Legend, ReferenceLine
} from 'recharts';
import {
  SectionCard, StatusBadge, ProgressBar, EmptyState, LIGHT_TOOLTIP_STYLE
} from '../components/UiPrimitives';

export default function EdgeServersPage({ simulationState }) {
  const servers = simulationState?.edge_servers || [];
  const serverHistory = simulationState?.server_history || {};
  const [selectedServerId, setSelectedServerId] = useState('ES_1');

  const selectedServer = servers.find((s) => s.server_id === selectedServerId) || servers[0] || null;
  const selectedHistory = selectedServer ? serverHistory[selectedServer.server_id] || [] : [];

  return (
    <div className="space-y-6">
      {/* Header Summary */}
      <SectionCard
        title="Edge Server Monitoring"
        subtitle="Click any edge server card below to inspect detailed resource availability, Transformer forecasts, and utilization trends."
        right={
          <div className="text-xs font-medium text-slate-600 bg-slate-100 border border-slate-200 rounded-lg px-3 py-1.5 tabular-nums">
            Active Nodes: <strong className="text-slate-900">{servers.length}</strong> · Overloaded:{' '}
            <strong className="text-red-600">{servers.filter((s) => s.status === 'CRITICAL').length}</strong>
          </div>
        }
      >
        {servers.length === 0 ? (
          <EmptyState message="No edge server records returned from /api/simulation/state." />
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
            {servers.map((srv) => {
              const isSelected = selectedServer?.server_id === srv.server_id;
              const bwPct =
                (Number(srv.bandwidth_usage || 0) / Math.max(1, Number(srv.total_bandwidth || 1))) * 100;

              return (
                <button
                  key={srv.server_id}
                  type="button"
                  onClick={() => setSelectedServerId(srv.server_id)}
                  className={`text-left rounded-xl p-4 border transition-all cursor-pointer ${
                    isSelected
                      ? 'bg-blue-50/40 border-blue-600 ring-2 ring-blue-600/15'
                      : 'bg-white border-slate-200 hover:border-slate-300 hover:shadow-xs'
                  }`}
                >
                  <div className="flex items-start justify-between gap-2 mb-3">
                    <div>
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-bold text-slate-900">{srv.server_id}</span>
                        <span className="text-xs font-medium text-slate-500">({srv.name})</span>
                      </div>
                      <p className="text-xs text-slate-500 mt-0.5">{srv.server_type}</p>
                    </div>
                    <StatusBadge status={srv.status} />
                  </div>

                  <div className="space-y-3">
                    <ProgressBar
                      label="CPU Utilization"
                      valuePct={srv.cpu_utilization}
                      detail={`Available: ${srv.available_cpu} / ${srv.total_cpu} cores`}
                    />
                    <ProgressBar
                      label="Memory Utilization"
                      valuePct={srv.memory_utilization}
                      detail={`Available: ${srv.available_memory} / ${srv.total_memory} GB`}
                    />
                    <ProgressBar
                      label="Bandwidth Usage"
                      valuePct={bwPct}
                      detail={`${srv.bandwidth_usage} / ${srv.total_bandwidth} Mbps (${srv.available_bandwidth} Mbps free)`}
                    />
                  </div>

                  <div className="mt-4 pt-3 border-t border-slate-200 grid grid-cols-3 gap-2 text-xs tabular-nums">
                    <div>
                      <span className="text-slate-500 block text-[11px]">Latency</span>
                      <span className="font-semibold text-slate-900">{srv.base_latency_ms} ms</span>
                    </div>
                    <div>
                      <span className="text-slate-500 block text-[11px]">Current Tasks</span>
                      <span className="font-semibold text-slate-900">
                        {srv.active_tasks_count} run / {srv.queue_length} q
                      </span>
                    </div>
                    <div>
                      <span className="text-slate-500 block text-[11px]">AI Pred CPU</span>
                      <span className="font-semibold text-blue-700">{srv.predicted_cpu}%</span>
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </SectionCard>

      {/* Detailed Server Resource Inspector */}
      {selectedServer && (
        <SectionCard
          title={`Detailed Resource Utilization: ${selectedServer.server_id} — ${selectedServer.name}`}
          subtitle={`${selectedServer.server_type} · ${selectedServer.core_frequency_ghz} GHz · Queue Capacity: ${selectedServer.queue_length}/${selectedServer.max_queue_capacity}`}
          right={<StatusBadge status={selectedServer.status} />}
        >
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 mb-6">
            <div className="enterprise-subcard p-3.5">
              <div className="text-xs text-slate-500">Available CPU Cores</div>
              <div className="text-lg font-semibold text-slate-900 mt-1 tabular-nums">
                {selectedServer.available_cpu} <span className="text-xs font-normal text-slate-500">/ {selectedServer.total_cpu}</span>
              </div>
            </div>
            <div className="enterprise-subcard p-3.5">
              <div className="text-xs text-slate-500">Available Memory</div>
              <div className="text-lg font-semibold text-slate-900 mt-1 tabular-nums">
                {selectedServer.available_memory} GB <span className="text-xs font-normal text-slate-500">/ {selectedServer.total_memory} GB</span>
              </div>
            </div>
            <div className="enterprise-subcard p-3.5">
              <div className="text-xs text-slate-500">Available Bandwidth</div>
              <div className="text-lg font-semibold text-slate-900 mt-1 tabular-nums">
                {selectedServer.available_bandwidth} <span className="text-xs font-normal text-slate-500">Mbps</span>
              </div>
            </div>
            <div className="enterprise-subcard p-3.5">
              <div className="text-xs text-slate-500">Predicted Next Load (t+1)</div>
              <div className="text-lg font-semibold text-blue-700 mt-1 tabular-nums">
                {selectedServer.predicted_cpu}% CPU · {selectedServer.predicted_memory}% Mem
              </div>
            </div>
          </div>

          <div className="h-64">
            {selectedHistory.length === 0 ? (
              <EmptyState message={`No simulation history recorded yet for ${selectedServer.server_id}. Run simulation steps to view its time-series utilization.`} />
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={selectedHistory}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis dataKey="step" stroke="#64748b" tick={{ fontSize: 11 }} />
                  <YAxis stroke="#64748b" tick={{ fontSize: 11 }} domain={[0, 100]} unit="%" />
                  <Tooltip contentStyle={LIGHT_TOOLTIP_STYLE} />
                  <Legend wrapperStyle={{ fontSize: '12px' }} />
                  <ReferenceLine y={85} stroke="#dc2626" strokeDasharray="4 4" />
                  <Line type="monotone" dataKey="cpu_utilization" name="Actual CPU (%)" stroke="#2563eb" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="predicted_cpu" name="Predicted CPU (%)" stroke="#d97706" strokeWidth={2} strokeDasharray="5 3" dot={false} />
                  <Line type="monotone" dataKey="memory_utilization" name="Memory (%)" stroke="#0f2942" strokeWidth={2} dot={false} />
                  <Line type="monotone" dataKey="bandwidth_pct" name="Bandwidth (%)" stroke="#64748b" strokeWidth={1.5} dot={false} />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </SectionCard>
      )}
    </div>
  );
}
