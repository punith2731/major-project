import React, { useState, useEffect } from 'react';
import {
  SectionCard, StatusBadge, ErrorAlert, EmptyState
} from '../components/UiPrimitives';
import { api } from '../services/api';

const PRESETS = {
  URLLC: { task_type: 'URLLC', cpu_required: 1.5, memory_required: 2.0, bandwidth_required: 100.0, data_size_mb: 1.5, computation_gflops: 4.0, deadline_ms: 25.0, priority: 4 },
  eMBB:  { task_type: 'eMBB',  cpu_required: 5.0, memory_required: 8.0, bandwidth_required: 500.0, data_size_mb: 20.0, computation_gflops: 15.0, deadline_ms: 80.0, priority: 2 },
  mMTC:  { task_type: 'mMTC',  cpu_required: 0.5, memory_required: 0.5, bandwidth_required: 30.0, data_size_mb: 0.5, computation_gflops: 1.0, deadline_ms: 150.0, priority: 1 },
};

const ALGO_OPTIONS = [
  { value: 'Transformer_Predictive_Scheduler', label: 'Transformer Predictive Scheduler (Proposed)' },
  { value: 'Least_Loaded', label: 'Least Loaded (Baseline)' },
  { value: 'Round_Robin', label: 'Round Robin (Baseline)' },
  { value: 'First_Fit', label: 'First Fit (Baseline)' },
];

export default function SchedulingPage({ simulationState, selectedAlgorithm, onTaskScheduled }) {
  const [taskForm, setTaskForm] = useState({
    ...PRESETS.URLLC,
    preferred_algorithm: selectedAlgorithm || 'Transformer_Predictive_Scheduler',
  });
  const [schedulingResult, setSchedulingResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState('');

  useEffect(() => {
    if (selectedAlgorithm) {
      setTaskForm((prev) => ({ ...prev, preferred_algorithm: selectedAlgorithm }));
    }
  }, [selectedAlgorithm]);

  const recentTasks = simulationState?.recent_tasks || [];

  const dispatchPayload = async (payload) => {
    setLoading(true);
    setErrorMsg('');
    try {
      const res = await api.scheduleTask({
        ...payload,
        cpu_required: Number(payload.cpu_required),
        memory_required: Number(payload.memory_required),
        bandwidth_required: Number(payload.bandwidth_required),
        data_size_mb: Number(payload.data_size_mb),
        computation_gflops: Number(payload.computation_gflops),
        deadline_ms: Number(payload.deadline_ms),
        priority: Number(payload.priority),
      });
      setSchedulingResult(res);
      if (onTaskScheduled) await onTaskScheduled();
    } catch (err) {
      setErrorMsg(`Task scheduling failed: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const handleGenerateNewTask = async () => {
    const classes = ['URLLC', 'eMBB', 'mMTC'];
    const pick = classes[Math.floor(Math.random() * classes.length)];
    const base = PRESETS[pick];
    const jitter = (val, factor = 0.25, decimals = 1) =>
      Number((val * (1 + (Math.random() * 2 - 1) * factor)).toFixed(decimals));

    const generated = {
      ...base,
      cpu_required: Math.max(0.2, jitter(base.cpu_required, 0.3, 1)),
      memory_required: Math.max(0.2, jitter(base.memory_required, 0.3, 1)),
      bandwidth_required: Math.max(10, Math.round(jitter(base.bandwidth_required, 0.25, 0))),
      deadline_ms: Math.max(15, Math.round(jitter(base.deadline_ms, 0.15, 0))),
      preferred_algorithm: taskForm.preferred_algorithm,
    };
    setTaskForm(generated);
    await dispatchPayload(generated);
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    await dispatchPayload(taskForm);
  };

  const inputCls =
    'w-full bg-white border border-slate-300 text-slate-900 rounded-lg px-3 py-1.5 text-xs focus:outline-none focus:border-blue-600 focus:ring-1 focus:ring-blue-600';

  return (
    <div className="space-y-6">
      {/* Top Action Header */}
      <SectionCard
        title="AI-Based Predictive Task Scheduling"
        subtitle="Generate a task or customize requirements to observe how the Transformer scheduler selects an optimal edge server using predicted availability."
        right={
          <button
            type="button"
            onClick={handleGenerateNewTask}
            disabled={loading}
            className="px-4 py-2 rounded-lg bg-[#0f2942] hover:bg-[#173b5e] text-white text-xs font-medium transition-colors cursor-pointer disabled:opacity-50"
          >
            {loading ? 'Allocating Task...' : '+ Generate New Task'}
          </button>
        }
      >
        <ErrorAlert message={errorMsg} onDismiss={() => setErrorMsg('')} />

        <div className="grid grid-cols-1 lg:grid-cols-3 gap-6 mt-2">
          {/* Task Parameter Form */}
          <form onSubmit={handleSubmit} className="enterprise-subcard p-4 space-y-4">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-900">Task Requirements</span>
              <div className="flex gap-1">
                {['URLLC', 'eMBB', 'mMTC'].map((type) => (
                  <button
                    key={type}
                    type="button"
                    onClick={() => setTaskForm((prev) => ({ ...PRESETS[type], preferred_algorithm: prev.preferred_algorithm }))}
                    className={`px-2 py-1 text-[11px] font-medium rounded border cursor-pointer ${
                      taskForm.task_type === type
                        ? 'bg-blue-50 border-blue-600 text-blue-700'
                        : 'bg-white border-slate-200 text-slate-600 hover:bg-slate-50'
                    }`}
                  >
                    {type}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <label className="text-xs font-medium text-slate-600 block mb-1">Scheduling Algorithm</label>
              <select
                value={taskForm.preferred_algorithm}
                onChange={(e) => setTaskForm({ ...taskForm, preferred_algorithm: e.target.value })}
                className={inputCls}
              >
                {ALGO_OPTIONS.map((opt) => (
                  <option key={opt.value} value={opt.value}>{opt.label}</option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-2 gap-3">
              {[
                ['Required CPU (Cores)', 'cpu_required', '0.1', '0.1'],
                ['Required Memory (GB)', 'memory_required', '0.1', '0.1'],
                ['Bandwidth (Mbps)', 'bandwidth_required', '1', '1'],
                ['Task Deadline (ms)', 'deadline_ms', '1', '5'],
                ['Compute (GFLOPs)', 'computation_gflops', '0.5', '0.1'],
                ['Priority (1–4)', 'priority', '1', '1'],
              ].map(([label, key, step, min]) => (
                <div key={key}>
                  <label className="text-[11px] text-slate-600 block mb-1">{label}</label>
                  <input
                    type="number"
                    step={step}
                    min={min}
                    max={key === 'priority' ? '4' : undefined}
                    value={taskForm[key]}
                    onChange={(e) => setTaskForm({ ...taskForm, [key]: e.target.value })}
                    className={inputCls}
                    required
                  />
                </div>
              ))}
            </div>

            <button
              type="submit"
              disabled={loading}
              className="w-full py-2 rounded-lg bg-blue-600 hover:bg-blue-700 text-white text-xs font-medium transition-colors cursor-pointer disabled:opacity-50"
            >
              Allocate Custom Task
            </button>
          </form>

          {/* Decision Explanation & Candidate Evaluation */}
          <div className="lg:col-span-2 space-y-4">
            {schedulingResult ? (
              <>
                <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                  <div className="enterprise-subcard p-3">
                    <div className="text-[11px] text-slate-500">Task ID</div>
                    <div className="text-sm font-semibold text-slate-900 mt-0.5 truncate">{schedulingResult.task_id}</div>
                  </div>
                  <div className="enterprise-subcard p-3">
                    <div className="text-[11px] text-slate-500">Required CPU / Memory</div>
                    <div className="text-sm font-semibold text-slate-900 mt-0.5 tabular-nums">
                      {schedulingResult.cpu_req ?? taskForm.cpu_required} cores · {schedulingResult.mem_req ?? taskForm.memory_required} GB
                    </div>
                  </div>
                  <div className="enterprise-subcard p-3">
                    <div className="text-[11px] text-slate-500">Task Deadline</div>
                    <div className="text-sm font-semibold text-slate-900 mt-0.5 tabular-nums">
                      {schedulingResult.deadline_ms} ms
                    </div>
                  </div>
                  <div className="enterprise-subcard p-3">
                    <div className="text-[11px] text-slate-500">Selected Edge Server</div>
                    <div className="text-sm font-bold text-blue-700 mt-0.5">
                      {schedulingResult.allocated_server ? `${schedulingResult.allocated_server} (${schedulingResult.server_name || ''})` : 'None Available'}
                    </div>
                  </div>
                  <div className="enterprise-subcard p-3">
                    <div className="text-[11px] text-slate-500">Allocation Status</div>
                    <div className="mt-1"><StatusBadge status={schedulingResult.status} /></div>
                  </div>
                  <div className="enterprise-subcard p-3">
                    <div className="text-[11px] text-slate-500">Est. Completion Time</div>
                    <div className={`text-sm font-semibold mt-0.5 tabular-nums ${schedulingResult.deadline_met ? 'text-emerald-700' : 'text-amber-700'}`}>
                      {schedulingResult.completion_time_ms ?? '—'} ms ({schedulingResult.deadline_met ? 'Within SLA' : 'Exceeds Deadline'})
                    </div>
                  </div>
                </div>

                {/* Simple Plain-English Decision Rationale */}
                <div className="rounded-lg border border-blue-200 bg-blue-50/50 p-3.5 text-xs text-slate-800">
                  <div className="font-semibold text-blue-900 mb-1">Scheduling Decision Explanation</div>
                  <p className="leading-relaxed">{schedulingResult.reason}</p>
                </div>

                {/* How AI Scheduler Evaluated Servers */}
                {schedulingResult.candidate_evaluations?.length > 0 && (
                  <div>
                    <div className="text-xs font-semibold text-slate-800 mb-2">
                      Edge Server Evaluation (Predicted Workload vs Remaining Capacity)
                    </div>
                    <div className="overflow-x-auto border border-slate-200 rounded-lg">
                      <table className="w-full text-left text-xs border-collapse tabular-nums">
                        <thead>
                          <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                            <th className="py-2 px-3">Server</th>
                            <th className="py-2 px-3 text-right">Predicted CPU</th>
                            <th className="py-2 px-3 text-right">Remaining CPU</th>
                            <th className="py-2 px-3 text-right">Remaining Mem</th>
                            <th className="py-2 px-3 text-right">Est. Delay</th>
                            <th className="py-2 px-3 text-right">Score</th>
                            <th className="py-2 px-3 text-center">Decision</th>
                          </tr>
                        </thead>
                        <tbody className="divide-y divide-slate-200">
                          {schedulingResult.candidate_evaluations.map((ev) => (
                            <tr key={ev.server_id} className={ev.selected ? 'bg-blue-50/70 font-medium' : 'hover:bg-slate-50'}>
                              <td className="py-2 px-3 text-slate-900 font-semibold">{ev.server_id}</td>
                              <td className="py-2 px-3 text-right text-blue-700">{ev.predicted_cpu}%</td>
                              <td className="py-2 px-3 text-right text-slate-700">{ev.remaining_cpu} cores</td>
                              <td className="py-2 px-3 text-right text-slate-700">{ev.remaining_memory} GB</td>
                              <td className="py-2 px-3 text-right text-slate-700">{ev.estimated_delay_ms} ms</td>
                              <td className="py-2 px-3 text-right text-slate-700">{ev.score ?? '—'}</td>
                              <td className="py-2 px-3 text-center">
                                {ev.selected ? (
                                  <span className="text-blue-700 font-semibold">Selected</span>
                                ) : !ev.feasible ? (
                                  <span className="text-red-600">{ev.rejection_cause || 'Insufficient Capacity'}</span>
                                ) : (
                                  <span className="text-slate-500">Feasible</span>
                                )}
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  </div>
                )}
              </>
            ) : (
              <EmptyState message='Click "+ Generate New Task" above or submit custom parameters on the left to inspect a live scheduling decision.' />
            )}
          </div>
        </div>
      </SectionCard>

      {/* Recent Task Allocations Table */}
      <SectionCard
        title="Recent Task Allocations"
        subtitle="Latest tasks processed across the 6G MEC platform"
        right={<span className="text-xs text-slate-500 tabular-nums">{recentTasks.length} records</span>}
      >
        {recentTasks.length === 0 ? (
          <EmptyState message="No tasks have been allocated yet." />
        ) : (
          <div className="overflow-x-auto border border-slate-200 rounded-lg">
            <table className="w-full text-left text-xs border-collapse tabular-nums">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                  <th className="py-2.5 px-3">Task ID</th>
                  <th className="py-2.5 px-3">Traffic Slice</th>
                  <th className="py-2.5 px-3 text-right">CPU Cores</th>
                  <th className="py-2.5 px-3 text-right">Memory</th>
                  <th className="py-2.5 px-3 text-right">Deadline</th>
                  <th className="py-2.5 px-3">Selected Server</th>
                  <th className="py-2.5 px-3">Status</th>
                  <th className="py-2.5 px-3 hidden xl:table-cell">Explanation</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {recentTasks.map((t) => (
                  <tr key={t.task_id} className="hover:bg-slate-50">
                    <td className="py-2 px-3 font-medium text-slate-900">{t.task_id}</td>
                    <td className="py-2 px-3 text-slate-700">{t.task_type}</td>
                    <td className="py-2 px-3 text-right text-slate-700">{t.cpu_req}</td>
                    <td className="py-2 px-3 text-right text-slate-700">{t.mem_req} GB</td>
                    <td className="py-2 px-3 text-right text-slate-700">{t.deadline_ms} ms</td>
                    <td className="py-2 px-3 font-semibold text-blue-700">{t.allocated_server || '—'}</td>
                    <td className="py-2 px-3"><StatusBadge status={t.status} /></td>
                    <td className="py-2 px-3 hidden xl:table-cell text-slate-500 max-w-md truncate" title={t.reason}>
                      {t.reason}
                    </td>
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
