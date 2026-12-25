import React, { useState, useEffect, useCallback } from 'react';
import Sidebar from './components/Sidebar';
import { ErrorAlert } from './components/UiPrimitives';
import OverviewPage from './pages/OverviewPage';
import EdgeServersPage from './pages/EdgeServersPage';
import WorkloadPredictionPage from './pages/WorkloadPredictionPage';
import SchedulingPage from './pages/SchedulingPage';
import SimulationPage from './pages/SimulationPage';
import AlgorithmComparisonPage from './pages/AlgorithmComparisonPage';
import PerformanceAnalyticsPage from './pages/PerformanceAnalyticsPage';
import DatasetInfoPage from './pages/DatasetInfoPage';
import { api } from './services/api';

const PAGE_TITLES = {
  overview: 'Overview',
  servers: 'Server Monitoring',
  prediction: 'AI Workload Prediction',
  scheduling: 'Task Scheduling',
  simulation: 'Simulation',
  comparison: 'Algorithm Comparison',
  analytics: 'Performance Analytics',
  dataset: 'Dataset Information',
};

export default function App() {
  const [activeTab, setActiveTab] = useState('overview');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [health, setHealth] = useState(null);
  const [simulationState, setSimulationState] = useState(null);
  const [isAutoStepping, setIsAutoStepping] = useState(false);
  const [selectedAlgorithm, setSelectedAlgorithm] = useState('Transformer_Predictive_Scheduler');
  const [speedMs, setSpeedMs] = useState(2000);
  const [errorBanner, setErrorBanner] = useState('');

  const refreshState = useCallback(async () => {
    try {
      const [state, healthRes] = await Promise.all([
        api.getSimulationState(),
        api.getHealth().catch(() => null),
      ]);
      setSimulationState(state);
      if (healthRes) setHealth(healthRes);
      if (state?.simulation_status?.selected_algorithm) {
        setSelectedAlgorithm(state.simulation_status.selected_algorithm);
      }
      setErrorBanner('');
    } catch (err) {
      setErrorBanner(`Backend connection error: ${err.message}`);
    }
  }, []);

  useEffect(() => {
    refreshState();
  }, [refreshState]);

  useEffect(() => {
    let interval = null;
    if (isAutoStepping) {
      interval = setInterval(async () => {
        try {
          const res = await api.stepSimulation(2, selectedAlgorithm);
          setSimulationState(res.state);
          setErrorBanner('');
        } catch (err) {
          setErrorBanner(`Simulation auto-step halted: ${err.message}`);
          setIsAutoStepping(false);
        }
      }, speedMs);
    }
    return () => {
      if (interval) clearInterval(interval);
    };
  }, [isAutoStepping, selectedAlgorithm, speedMs]);

  const handleStepSimulation = async (numTasks = 2) => {
    try {
      const res = await api.stepSimulation(numTasks, selectedAlgorithm);
      setSimulationState(res.state);
      setErrorBanner('');
    } catch (err) {
      setErrorBanner(`Simulation step failed: ${err.message}`);
    }
  };

  const handleStartSimulation = async (numTasks = 2) => {
    try {
      const res = await api.startSimulation();
      setSimulationState(res.state);
      setIsAutoStepping(true);
      await handleStepSimulation(numTasks);
    } catch (err) {
      setErrorBanner(`Failed to start simulation: ${err.message}`);
    }
  };

  const handlePauseSimulation = async () => {
    setIsAutoStepping(false);
    try {
      const res = await api.pauseSimulation();
      setSimulationState(res.state);
      setErrorBanner('');
    } catch (err) {
      setErrorBanner(`Failed to pause simulation: ${err.message}`);
    }
  };

  const handleResetSimulation = async () => {
    setIsAutoStepping(false);
    try {
      const res = await api.resetSimulation(42, selectedAlgorithm);
      setSimulationState(res.state);
      setErrorBanner('');
    } catch (err) {
      setErrorBanner(`Reset failed: ${err.message}`);
    }
  };

  const simStatus = simulationState?.simulation_status || {};

  return (
    <div className="min-h-screen bg-[#f8fafc] text-slate-900 flex">
      <Sidebar
        activeTab={activeTab}
        setActiveTab={setActiveTab}
        collapsed={sidebarCollapsed}
        setCollapsed={setSidebarCollapsed}
        mobileOpen={mobileMenuOpen}
        setMobileOpen={setMobileMenuOpen}
        health={health}
      />

      <div
        className={`flex-1 flex flex-col min-w-0 transition-all duration-200 ${
          sidebarCollapsed ? 'lg:pl-[72px]' : 'lg:pl-64'
        }`}
      >
        {/* Clean Enterprise Top Header */}
        <header className="h-16 bg-white border-b border-slate-200 px-4 sm:px-6 flex items-center justify-between sticky top-0 z-20">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="lg:hidden p-2 rounded-lg text-slate-600 hover:bg-slate-100 cursor-pointer"
              aria-label="Open navigation menu"
            >
              <svg className="w-5 h-5" fill="none" stroke="currentColor" viewBox="0 0 24 24">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth="2" d="M4 6h16M4 12h16M4 18h16" />
              </svg>
            </button>
            <div className="min-w-0">
              <div className="text-sm font-semibold text-slate-900 truncate">
                {PAGE_TITLES[activeTab]}
              </div>
              <div className="text-xs text-slate-500 hidden sm:block truncate">
                Transformer-Based Predictive Resource Scheduling for 6G MEC
              </div>
            </div>
          </div>

          <div className="flex items-center gap-3 text-xs">
            <div className="hidden md:flex items-center gap-2 px-3 py-1.5 rounded-lg bg-slate-50 border border-slate-200 text-slate-600 tabular-nums">
              <span>Step <strong className="text-slate-900">{simStatus.current_step ?? 0}</strong></span>
              <span className="text-slate-300">|</span>
              <span className="text-blue-700 font-medium">
                {selectedAlgorithm.replace(/_/g, ' ')}
              </span>
            </div>

            <button
              type="button"
              onClick={refreshState}
              className="px-3 py-1.5 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-slate-700 font-medium transition-colors cursor-pointer"
            >
              Refresh
            </button>
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 max-w-[1440px] w-full mx-auto space-y-5">
          <ErrorAlert message={errorBanner} onDismiss={() => setErrorBanner('')} />

          {activeTab === 'overview' && (
            <OverviewPage
              simulationState={simulationState}
              onStepSimulation={handleStepSimulation}
              onNavigate={setActiveTab}
            />
          )}
          {activeTab === 'servers' && (
            <EdgeServersPage simulationState={simulationState} />
          )}
          {activeTab === 'prediction' && (
            <WorkloadPredictionPage />
          )}
          {activeTab === 'scheduling' && (
            <SchedulingPage
              simulationState={simulationState}
              selectedAlgorithm={selectedAlgorithm}
              onTaskScheduled={refreshState}
            />
          )}
          {activeTab === 'simulation' && (
            <SimulationPage
              simulationState={simulationState}
              isAutoStepping={isAutoStepping}
              onStartSimulation={handleStartSimulation}
              onPauseSimulation={handlePauseSimulation}
              onResetSimulation={handleResetSimulation}
              onGenerateTasks={handleStepSimulation}
              selectedAlgorithm={selectedAlgorithm}
              onAlgorithmChange={setSelectedAlgorithm}
              speedMs={speedMs}
              onSpeedChange={setSpeedMs}
            />
          )}
          {activeTab === 'comparison' && (
            <AlgorithmComparisonPage />
          )}
          {activeTab === 'analytics' && (
            <PerformanceAnalyticsPage simulationState={simulationState} />
          )}
          {activeTab === 'dataset' && (
            <DatasetInfoPage />
          )}
        </main>
      </div>
    </div>
  );
}
