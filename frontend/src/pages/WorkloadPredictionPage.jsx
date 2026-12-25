import React, { useState, useEffect } from 'react';
import {
  LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, ResponsiveContainer, Legend, ReferenceLine
} from 'recharts';
import {
  SectionCard, KpiCard, LoadingState, EmptyState, ErrorAlert, LIGHT_TOOLTIP_STYLE
} from '../components/UiPrimitives';
import { api } from '../services/api';

export default function WorkloadPredictionPage() {
  const [selectedServer, setSelectedServer] = useState('ES_1');
  const [forecastData, setForecastData] = useState(null);
  const [chartData, setChartData] = useState(null);
  const [modelMetrics, setModelMetrics] = useState(null);
  const [loading, setLoading] = useState(true);
  const [errorMsg, setErrorMsg] = useState('');

  const serverOptions = [
    { id: 'ES_1', name: 'Micro-Edge BS' },
    { id: 'ES_2', name: 'Macro-MEC Core' },
    { id: 'ES_3', name: 'Vehicular RSU' },
    { id: 'ES_4', name: 'Industrial 6G' },
    { id: 'ES_5', name: 'Femto-Edge Cell' },
  ];

  useEffect(() => {
    let cancelled = false;
    async function loadAll() {
      setLoading(true);
      setErrorMsg('');
      try {
        const [predRes, chartRes, metricsRes] = await Promise.all([
          api.predictWorkload(selectedServer),
          api.getPredictionChart(selectedServer, 48),
          api.getModelMetrics(),
        ]);
        if (!cancelled) {
          setForecastData(predRes);
          setChartData(chartRes);
          setModelMetrics(metricsRes);
        }
      } catch (err) {
        if (!cancelled) setErrorMsg(`Failed to fetch Transformer predictions: ${err.message}`);
      } finally {
        if (!cancelled) setLoading(false);
      }
    }
    loadAll();
    return () => { cancelled = true; };
  }, [selectedServer]);

  const combinedSeries = (() => {
    if (!chartData) return [];
    const hist = (chartData.historical || []).map((h) => ({
      label: h.timestamp ? h.timestamp.slice(11, 16) : `t-${48 - h.index}`,
      actual_cpu: h.actual_cpu,
      predicted_cpu: h.predicted_cpu,
      actual_memory: h.actual_memory,
      predicted_memory: h.predicted_memory,
      segment: 'Historical / Backtest',
    }));

    const fore = (chartData.forecast || []).map((f) => ({
      label: `+${f.horizon_step * 5}m`,
      actual_cpu: null,
      predicted_cpu: f.predicted_cpu,
      actual_memory: null,
      predicted_memory: f.predicted_memory,
      isForecast: true,
      segment: 'Prediction Horizon',
    }));

    return [...hist, ...fore];
  })();

  const forecastStartLabel = combinedSeries.find((d) => d.isForecast)?.label;
  const horizonData = forecastData?.forecast_steps || [];
  const liveMetrics = chartData?.live_metrics || {};
  const transformerHeldOut = modelMetrics?.Transformer || null;

  return (
    <div className="space-y-6">
      {/* Explanation & Server Selector */}
      <SectionCard
        title="AI Workload Prediction (PyTorch Transformer)"
        subtitle="The Transformer model analyzes historical server workloads to forecast future resource requirements."
        right={
          <div className="flex flex-wrap gap-1.5 bg-slate-100 p-1 rounded-lg border border-slate-200">
            {serverOptions.map((srv) => (
              <button
                key={srv.id}
                type="button"
                onClick={() => setSelectedServer(srv.id)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors cursor-pointer ${
                  selectedServer === srv.id
                    ? 'bg-[#0f2942] text-white'
                    : 'text-slate-600 hover:text-slate-900 hover:bg-white'
                }`}
              >
                {srv.id}
              </button>
            ))}
          </div>
        }
      >
        <div className="flex flex-wrap items-center gap-3 text-xs">
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-blue-50 text-blue-700 border border-blue-200 font-medium">
            <span className="w-2 h-2 rounded-full bg-blue-600" />
            Historical Data (Actual Telemetry)
          </span>
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-amber-50 text-amber-800 border border-amber-200 font-medium">
            <span className="w-2 h-2 rounded-full bg-amber-600" />
            Predicted Data (Transformer Model Output)
          </span>
          <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-slate-100 text-slate-700 border border-slate-200 font-medium">
            Prediction Horizon: Next 6 Steps (30 Minutes)
          </span>
          <span className="ml-auto text-slate-500">
            Inference Engine: <strong className="text-slate-900">{forecastData?.model_used || 'Checking...'}</strong>
          </span>
        </div>
      </SectionCard>

      <ErrorAlert message={errorMsg} onDismiss={() => setErrorMsg('')} />

      {loading ? (
        <LoadingState message={`Running PyTorch Transformer inference for ${selectedServer}...`} />
      ) : (
        <>
          {/* Evaluation KPI Summary */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
            <KpiCard
              label="Avg Predicted CPU (Next 30m)"
              value={forecastData?.avg_predicted_cpu !== undefined ? `${forecastData.avg_predicted_cpu}%` : 'N/A'}
              subtitle={`Server ${selectedServer}`}
              accent="blue"
            />
            <KpiCard
              label="Avg Predicted Memory (Next 30m)"
              value={forecastData?.avg_predicted_memory !== undefined ? `${forecastData.avg_predicted_memory}%` : 'N/A'}
              subtitle={`Window BW: ${forecastData?.avg_predicted_bandwidth ?? 'N/A'} Mbps`}
              accent="navy"
            />
            <KpiCard
              label="Rolling Backtest CPU MAE / RMSE"
              value={liveMetrics.cpu_mae !== undefined ? `${liveMetrics.cpu_mae}% / ${liveMetrics.cpu_rmse}%` : 'N/A'}
              subtitle={`MAPE: ${liveMetrics.cpu_mape ?? 'N/A'}% (${liveMetrics.evaluated_points ?? 0} pts)`}
              accent="green"
            />
            <KpiCard
              label="Held-Out Test R² (Normalized)"
              value={transformerHeldOut?.normalized?.R2 ?? transformerHeldOut?.overall?.R2 ?? 'N/A'}
              subtitle={`Norm MAE: ${transformerHeldOut?.normalized?.MAE ?? 'N/A'}`}
              badge="Verified"
              accent="green"
            />
          </div>

          {/* Two Distinct Line Charts: CPU & Memory Actual vs Predicted */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <SectionCard
              title={`Actual vs Predicted CPU Utilization (${selectedServer})`}
              subtitle="Historical telemetry vs Transformer forecast and 30-minute Prediction Horizon"
            >
              <div className="h-64">
                {combinedSeries.length === 0 ? (
                  <EmptyState message="No CPU prediction series returned from /api/prediction-chart." />
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={combinedSeries}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="label" stroke="#64748b" tick={{ fontSize: 10 }} minTickGap={18} />
                      <YAxis stroke="#64748b" tick={{ fontSize: 11 }} domain={[0, 100]} unit="%" />
                      <Tooltip contentStyle={LIGHT_TOOLTIP_STYLE} />
                      <Legend wrapperStyle={{ fontSize: '12px' }} />
                      {forecastStartLabel && (
                        <ReferenceLine
                          x={forecastStartLabel}
                          stroke="#0f2942"
                          strokeDasharray="4 4"
                          label={{ value: 'Prediction Horizon →', fill: '#0f2942', fontSize: 10, position: 'top' }}
                        />
                      )}
                      <Line connectNulls={false} type="monotone" dataKey="actual_cpu" name="Actual CPU (%)" stroke="#2563eb" strokeWidth={2.2} dot={false} />
                      <Line connectNulls={false} type="monotone" dataKey="predicted_cpu" name="Predicted CPU (%)" stroke="#d97706" strokeWidth={2.2} strokeDasharray="5 3" dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                )}
              </div>
            </SectionCard>

            <SectionCard
              title={`Actual vs Predicted Memory Utilization (${selectedServer})`}
              subtitle="Historical memory trace vs Transformer forecast and 30-minute Prediction Horizon"
            >
              <div className="h-64">
                {combinedSeries.length === 0 ? (
                  <EmptyState message="No memory prediction series returned from /api/prediction-chart." />
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={combinedSeries}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                      <XAxis dataKey="label" stroke="#64748b" tick={{ fontSize: 10 }} minTickGap={18} />
                      <YAxis stroke="#64748b" tick={{ fontSize: 11 }} domain={[0, 100]} unit="%" />
                      <Tooltip contentStyle={LIGHT_TOOLTIP_STYLE} />
                      <Legend wrapperStyle={{ fontSize: '12px' }} />
                      {forecastStartLabel && (
                        <ReferenceLine
                          x={forecastStartLabel}
                          stroke="#0f2942"
                          strokeDasharray="4 4"
                          label={{ value: 'Prediction Horizon →', fill: '#0f2942', fontSize: 10, position: 'top' }}
                        />
                      )}
                      <Line connectNulls={false} type="monotone" dataKey="actual_memory" name="Actual Memory (%)" stroke="#0f2942" strokeWidth={2.2} dot={false} />
                      <Line connectNulls={false} type="monotone" dataKey="predicted_memory" name="Predicted Memory (%)" stroke="#059669" strokeWidth={2.2} strokeDasharray="5 3" dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                )}
              </div>
            </SectionCard>
          </div>

          {/* Future Horizon Table + Held-Out Model Metrics */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-5">
            <SectionCard
              title={`Future Workload Prediction Horizon (${selectedServer})`}
              subtitle="Multi-step Transformer output (5-minute intervals)"
            >
              {horizonData.length === 0 ? (
                <EmptyState message="No forecast horizon steps available." />
              ) : (
                <div className="overflow-x-auto border border-slate-200 rounded-lg">
                  <table className="w-full text-left text-xs border-collapse tabular-nums">
                    <thead>
                      <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                        <th className="py-2.5 px-3">Prediction Horizon</th>
                        <th className="py-2.5 px-3 text-right">Predicted CPU</th>
                        <th className="py-2.5 px-3 text-right">Predicted Memory</th>
                        <th className="py-2.5 px-3 text-right">Predicted Bandwidth</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {horizonData.map((step) => (
                        <tr key={step.horizon_step} className="hover:bg-slate-50">
                          <td className="py-2.5 px-3 font-medium text-slate-900">
                            t+{step.horizon_step} (+{step.horizon_step * 5} min)
                          </td>
                          <td className="py-2.5 px-3 text-right font-semibold text-blue-700">{step.predicted_cpu}%</td>
                          <td className="py-2.5 px-3 text-right font-semibold text-emerald-700">{step.predicted_memory}%</td>
                          <td className="py-2.5 px-3 text-right text-slate-700">{step.predicted_bandwidth} Mbps</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </SectionCard>

            <SectionCard
              title="Prediction Evaluation Metrics (Held-Out Test Set)"
              subtitle="Transformer vs baseline forecasting models evaluated on unseen test windows"
            >
              {modelMetrics && !modelMetrics.error ? (
                <div className="overflow-x-auto border border-slate-200 rounded-lg">
                  <table className="w-full text-left text-xs border-collapse tabular-nums">
                    <thead>
                      <tr className="bg-slate-50 border-b border-slate-200 text-slate-600 font-semibold">
                        <th className="py-2.5 px-3">Model</th>
                        <th className="py-2.5 px-3 text-right">CPU MAE</th>
                        <th className="py-2.5 px-3 text-right">Mem MAE</th>
                        <th className="py-2.5 px-3 text-right">Norm MAE</th>
                        <th className="py-2.5 px-3 text-right">MAPE</th>
                        <th className="py-2.5 px-3 text-right">Norm R²</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {Object.entries(modelMetrics).map(([name, m]) => {
                        const isProp = name === 'Transformer';
                        return (
                          <tr key={name} className={isProp ? 'bg-blue-50/60 font-medium' : 'hover:bg-slate-50'}>
                            <td className="py-2.5 px-3 text-slate-900">
                              {name.replace(/_/g, ' ')} {isProp && <span className="text-blue-700 text-[11px]">(Proposed)</span>}
                            </td>
                            <td className="py-2.5 px-3 text-right text-slate-700">{m.targets?.CPU_Utilization?.MAE ?? '—'}%</td>
                            <td className="py-2.5 px-3 text-right text-slate-700">{m.targets?.Memory_Utilization?.MAE ?? '—'}%</td>
                            <td className="py-2.5 px-3 text-right text-slate-700">{m.normalized?.MAE ?? m.overall?.MAE}</td>
                            <td className="py-2.5 px-3 text-right text-slate-700">{m.overall?.MAPE}%</td>
                            <td className="py-2.5 px-3 text-right font-semibold text-emerald-700">{m.normalized?.R2 ?? m.overall?.R2}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              ) : (
                <EmptyState message={modelMetrics?.error || 'Model evaluation metrics unavailable.'} />
              )}
            </SectionCard>
          </div>
        </>
      )}
    </div>
  );
}
