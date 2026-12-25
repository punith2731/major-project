/**
 * API Service for Communicating with FastAPI Backend
 * Preserves all existing endpoints and surfaces descriptive HTTP errors.
 */

const API_BASE = '/api';

async function requestJson(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body?.detail) {
        detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      // ignore non-JSON error body
    }
    throw new Error(detail);
  }
  return res.json();
}

export const api = {
  getHealth: () => requestJson(`${API_BASE}/health`),

  getServers: () => requestJson(`${API_BASE}/servers`),

  getWorkload: (serverId = null, limit = 50) => {
    const query = serverId
      ? `?server_id=${encodeURIComponent(serverId)}&limit=${limit}`
      : `?limit=${limit}`;
    return requestJson(`${API_BASE}/workload${query}`);
  },

  predictWorkload: (serverId) =>
    requestJson(`${API_BASE}/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ server_id: serverId }),
    }),

  getPredictionChart: (serverId = 'ES_1', historyLimit = 48) =>
    requestJson(
      `${API_BASE}/prediction-chart?server_id=${encodeURIComponent(serverId)}&history_limit=${historyLimit}`
    ),

  getModelMetrics: () => requestJson(`${API_BASE}/model-metrics`),

  scheduleTask: (taskData) =>
    requestJson(`${API_BASE}/schedule`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(taskData),
    }),

  getSchedulingResults: () => requestJson(`${API_BASE}/scheduling-results`),

  getPerformanceBenchmark: () => requestJson(`${API_BASE}/performance`),

  getPublicationExperiments: () => requestJson(`${API_BASE}/publication-experiments`),

  runPerformanceBenchmark: () =>
    requestJson(`${API_BASE}/performance/run`, { method: 'POST' }),

  getSimulationState: () => requestJson(`${API_BASE}/simulation/state`),

  startSimulation: () =>
    requestJson(`${API_BASE}/simulation/start`, { method: 'POST' }),

  pauseSimulation: () =>
    requestJson(`${API_BASE}/simulation/pause`, { method: 'POST' }),

  stepSimulation: (numTasks = 2, algorithm = null) =>
    requestJson(`${API_BASE}/simulation/step`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ num_incoming_tasks: numTasks, algorithm }),
    }),

  resetSimulation: (seed = 42, algorithm = 'Transformer_Predictive_Scheduler') =>
    requestJson(`${API_BASE}/simulation/reset`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ random_seed: seed, algorithm }),
    }),
};
