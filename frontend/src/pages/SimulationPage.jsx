import React, { useState } from 'react';
import {
  KpiCard, SectionCard, StatusBadge, ProgressBar, EmptyState
} from '../components/UiPrimitives';

export default function SimulationPage({
  simulationState,
  isAutoStepping,
  onStartSimulation,
  onPauseSimulation,
  onResetSimulation,
  onGenerateTasks,
  selectedAlgorithm,
  onAlgorithmChange,
  speedMs,
  onSpeedChange,
}) {
  const [batchSize, setBatchSize] = useState(2);

  const summary = simulationState?.summary_metrics || {};
  const status = simulationState?.simulation_status || {};
  const servers = simulationState?.edge_servers || [];
  const recentTasks = simulationState?.recent_tasks || [];
  const logs = simulationState?.simulation_logs || [];

  const totalTasks = summary.total_tasks_generated ?? 0;
  const allocatedTasks = summary.total_allocated ?? 0;
  const failedTasks = (summary.total_rejected ?? 0) + (summary.deadline_missed_tasks ?? 0);
  const pendingTasks = (summary.running_tasks ?? 0) + (summary.queued_tasks ?? 0);

  return (
    <div className="space-y-6">
      {/* Interactive Simulation Control Toolbar */}
      <SectionCard
        title="Interactive MEC Simulation Environment"
        subtitle="Control stochastic 6G workload arrivals, switch scheduling policies, and watch live task-to-server assignments."
        right={
          <span className={`inline-flex items-center gap-1.5 px-3 py-1 rounded-full text-xs font-medium border ${
            isAutoStepping
              ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
              : 'bg-slate-100 text-slate-600 border-slate-200'
          }`}>
            <span className={`w-2 h-2 rounded-full ${isAutoStepping ? 'bg-emerald-500 animate-pulse' : 'bg-slate-400'}`} />
            {isAutoStepping ? 'Simulation Running' : 'Simulation Paused'} · Step {status.current_step ?? 0}
          </span>
        }
      >
        <div className="flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={() => onStartSimulation(batchSize)}
            disabled={isAutoStepping}
            className="px-4 py-2 rounded-lg bg-emerald-600 hover:bg-emerald-700 text-white text-xs font-medium transition-colors cursor-pointer disabled:opacity-45"
          >
            Start Simulation
          </button>

          <button
            type="button"
            onClick={onPauseSimulation}
            disabled={!isAutoStepping}
            className="px-4 py-2 rounded-lg bg-amber-600 hover:bg-amber-700 text-white text-xs font-medium transition-colors cursor-pointer disabled:opacity-45"
          >
            Pause Simulation
          </button>

          <button
            type="button"
            onClick={onResetSimulation}
            className="px-4 py-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-slate-700 text-xs font-medium transition-colors cursor-pointer"
          >
            Reset Simulation
          </button>

          <div className="h-6 w-px bg-slate-200 hidden sm:block" />

          <div className="flex items-center gap-2">
            <select
              aria-label="Tasks per generation step"
              value={batchSize}
              onChange={(e) => setBatchSize(Number(e.target.value))}
              className="bg-white border border-slate-300 text-slate-700 rounded-lg px-2.5 py-2 text-xs"
            >
              <option value={1}>1 Task</option>
              <option value={2}>2 Tasks</option>
              <option value={5}>5 Tasks</option>
              <option value={10}>10 Tasks</option>
            </select>
            <button
              type="button"
              onClick={() => onGenerateTasks(batchSize)}
              className="px-4 py-2 rounded-lg bg-[#0f2942] hover:bg-[#173b5e] text-white text-xs font-medium transition-colors cursor-pointer"
            >
              Generate Tasks (+{batchSize})
            </button>
          </div>

          <div className="ml-auto flex flex-wrap items-center gap-2">
            <select
              aria-label="Active scheduling algorithm"
              value={selectedAlgorithm}
              onChange={(e) => onAlgorithmChange(e.target.value)}
              className="bg-white border border-slate-300 text-slate-700 rounded-lg px-3 py-2 text-xs"
            >
              <option value="Transformer_Predictive_Scheduler">Transformer Predictive Scheduler</option>
              <option value="Least_Loaded">Least Loaded</option>
              <option value="Round_Robin">Round Robin</option>
              <option value="First_Fit">First Fit</option>
            </select>

            <select
              aria-label="Auto simulation speed"
              value={speedMs}
              onChange={(e) => onSpeedChange(Number(e.target.value))}
              className="bg-white border border-slate-300 text-slate-700 rounded-lg px-2.5 py-2 text-xs"
            >
              <option value={3000}>0.5x (3s)</option>
              <option value={2000}>1x (2s)</option>
              <option value={1000}>2x (1s)</option>
              <option value={500}>4x (0.5s)</option>
            </select>
          </div>
        </div>
      </SectionCard>

      {/* 4 Required Simulation KPIs */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <KpiCard
          label="Total Tasks"
          value={totalTasks}
          subtitle={`Simulation Clock: ${status.simulation_time_ms ?? 0} ms`}
          accent="blue"
        />
        <KpiCard
          label="Allocated Tasks"
          value={allocatedTasks}
          subtitle={`${summary.completed_tasks ?? 0} completed within SLA`}
          accent="green"
        />
        <KpiCard
          label="Failed Tasks"
          value={failedTasks}
          subtitle={`${summary.total_rejected ?? 0} rejected · ${summary.deadline_missed_tasks ?? 0} deadline missed`}
          accent={failedTasks > 0 ? 'red' : 'navy'}
        />
        <KpiCard
          label="Pending Tasks"
          value={pendingTasks}
          subtitle={`${summary.running_tasks ?? 0} running · ${summary.queued_tasks ?? 0} queued`}
          accent="amber"
        />
      </div>

      {/* Visual Representation: Tasks Assigned to Edge Servers */}
      <SectionCard
        title="Live Task-to-Server Assignment Topology"
        subtitle="Visual view showing incoming tasks distributed across the 5 heterogeneous edge servers"
      >
        {servers.length === 0 ? (
          <EmptyState message="Edge server topology unavailable." />
        ) : (
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-5 gap-4">
            {servers.map((srv) => {
              const assignedHere = recentTasks.filter((t) => t.allocated_server === srv.server_id).slice(0, 6);
              return (
                <div key={srv.server_id} className="enterprise-subcard p-4 flex flex-col justify-between space-y-3">
                  <div>
                    <div className="flex items-center justify-between mb-1">
                      <span className="text-sm font-bold text-slate-900">{srv.server_id}</span>
                      <StatusBadge status={srv.status} />
                    </div>
                    <div className="text-xs text-slate-500 mb-3">{srv.name}</div>
                    <ProgressBar label="CPU Load" valuePct={srv.cpu_utilization} />
                    <div className="text-[11px] text-slate-500 mt-1.5 tabular-nums">
                      Pred CPU: <strong className="text-blue-700">{srv.predicted_cpu}%</strong> · Active: {srv.active_tasks_count}
                    </div>
                  </div>

                  <div className="pt-2 border-t border-slate-200">
                    <div className="text-[11px] font-medium text-slate-600 mb-1.5">Recent Assigned Tasks</div>
                    {assignedHere.length === 0 ? (
                      <div className="text-[11px] text-slate-400 italic py-2">No tasks assigned yet</div>
                    ) : (
                      <div className="space-y-1.5">
                        {assignedHere.map((task) => (
                          <div
                            key={task.task_id}
                            className="bg-white border border-slate-200 rounded px-2 py-1 flex items-center justify-between text-[11px]"
                          >
                            <span className="font-medium text-slate-800 truncate">{task.task_type}</span>
                            <span className={`font-semibold ${
                              task.status === 'COMPLETED' ? 'text-emerald-700' :
                              task.status === 'RUNNING' ? 'text-blue-700' :
                              task.status === 'QUEUED' ? 'text-amber-700' : 'text-red-600'
                            }`}>
                              {task.status}
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </SectionCard>

      {/* Clean Simulation Event Feed */}
      <SectionCard
        title="Simulation Event Feed"
        subtitle="Chronological log of task arrivals, placements, completions, and rejections"
      >
        {logs.length === 0 ? (
          <EmptyState message='No simulation events yet. Click "Start Simulation" or "Generate Tasks" above.' />
        ) : (
          <div className="overflow-x-auto border border-slate-200 rounded-lg max-h-72 overflow-y-auto">
            <table className="w-full text-left text-xs border-collapse tabular-nums">
              <thead className="sticky top-0 bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                <tr>
                  <th className="py-2 px-3">Step</th>
                  <th className="py-2 px-3">Clock</th>
                  <th className="py-2 px-3">Event</th>
                  <th className="py-2 px-3">Details</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {logs.slice(0, 20).map((log, i) => (
                  <tr key={i} className="hover:bg-slate-50">
                    <td className="py-2 px-3 text-slate-700">{log.step}</td>
                    <td className="py-2 px-3 text-slate-500">{log.time_ms} ms</td>
                    <td className="py-2 px-3"><StatusBadge status={log.event_type} /></td>
                    <td className="py-2 px-3 text-slate-700">{log.message}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </SectionCard>
    </div>
  );
}
