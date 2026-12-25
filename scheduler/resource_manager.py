"""
Edge Server Resource Manager
Maintains edge server capacities, current resource states,
predicted workloads, active task lifecycles, and queue management.
"""

from typing import Dict, List, Optional
try:
    from .task_generator import Task
except ImportError:
    from task_generator import Task

class EdgeServer:
    def __init__(
        self,
        server_id: str,
        name: str,
        server_type: str,
        total_cpu_cores: float,
        total_memory_gb: float,
        total_bandwidth_mbps: float,
        base_latency_ms: float,
        core_frequency_ghz: float = 3.0,
        max_queue_capacity: int = 30
    ):
        self.server_id = server_id
        self.name = name
        self.server_type = server_type
        self.total_cpu_cores = total_cpu_cores
        self.total_memory_gb = total_memory_gb
        self.total_bandwidth_mbps = total_bandwidth_mbps
        self.base_latency_ms = base_latency_ms
        self.core_frequency_ghz = core_frequency_ghz
        self.max_queue_capacity = max_queue_capacity
        
        # Dynamic states
        self.current_cpu_util: float = 20.0 # Percent [0-100]
        self.current_mem_util: float = 25.0 # Percent [0-100]
        self.current_bw_util: float = 100.0 # Mbps
        
        # Forecasted workloads (from PyTorch Transformer)
        self.predicted_cpu: float = 20.0
        self.predicted_mem: float = 25.0
        self.predicted_bw: float = 100.0
        self.forecast_steps: List[dict] = []
        
        # Task lifecycles
        self.running_tasks: List[Task] = []
        self.task_queue: List[Task] = []
        self.completed_tasks_history: List[Task] = []
        
        self.total_allocated_cpu: float = 0.0
        self.total_allocated_mem: float = 0.0
        self.total_allocated_bw: float = 0.0

    @property
    def available_cpu(self) -> float:
        # Remaining physical CPU cores
        used_cores = (self.current_cpu_util / 100.0) * self.total_cpu_cores + self.total_allocated_cpu
        return max(0.0, self.total_cpu_cores - used_cores)

    @property
    def available_memory(self) -> float:
        used_mem = (self.current_mem_util / 100.0) * self.total_memory_gb + self.total_allocated_mem
        return max(0.0, self.total_memory_gb - used_mem)

    @property
    def available_bandwidth(self) -> float:
        used_bw = self.current_bw_util + self.total_allocated_bw
        return max(0.0, self.total_bandwidth_mbps - used_bw)

    @property
    def queue_length(self) -> int:
        return len(self.task_queue)

    @property
    def active_tasks_count(self) -> int:
        return len(self.running_tasks)

    def can_accommodate(self, task: Task) -> bool:
        """
        Validates hard resource capacity constraints.
        Task can be admitted if memory and bandwidth fit, and either:
        1. Sufficient CPU cores are free right now, OR
        2. Queue capacity has space to buffer the task.
        """
        has_mem = self.available_memory >= task.memory_required
        has_bw = self.available_bandwidth >= task.bandwidth_required
        
        if not (has_mem and has_bw):
            return False
            
        # Immediate core availability or queue space
        if self.available_cpu >= task.cpu_required:
            return True
        return len(self.task_queue) < self.max_queue_capacity

    def get_estimated_queue_delay_ms(self, task: Task) -> float:
        """Estimates queue wait time based on currently running tasks."""
        if not self.task_queue and self.available_cpu >= task.cpu_required:
            return 0.0
            
        # Sum remaining execution times of queued tasks
        wait_time = sum(getattr(t, "remaining_exec_ms", t.execution_time_ms) for t in self.task_queue)
        # Factor in running tasks congestion
        if self.running_tasks:
            min_running = min(getattr(t, "remaining_exec_ms", 5.0) for t in self.running_tasks)
            wait_time += min_running
        return round(float(wait_time), 2)

    def allocate(self, task: Task, current_time_ms: float):
        """Allocates task either to running execution or waiting queue."""
        if self.available_cpu >= task.cpu_required:
            # Immediate Execution
            task.status = "RUNNING"
            task.queue_wait_time_ms = 0.0
            self.running_tasks.append(task)
            self.total_allocated_cpu += task.cpu_required
            self.total_allocated_mem += task.memory_required
            self.total_allocated_bw += task.bandwidth_required
            
            # Timestamp calculation
            task.completion_timestamp_ms = current_time_ms + task.total_completion_time_ms
            task.remaining_exec_ms = task.execution_time_ms
        else:
            # Enter Server Queue
            task.status = "QUEUED"
            task.queue_wait_time_ms = self.get_estimated_queue_delay_ms(task)
            task.total_completion_time_ms += task.queue_wait_time_ms
            task.completion_timestamp_ms = current_time_ms + task.total_completion_time_ms
            task.remaining_exec_ms = task.execution_time_ms
            
            self.task_queue.append(task)
            self.total_allocated_mem += task.memory_required
            self.total_allocated_bw += task.bandwidth_required

    def advance_time(self, current_time_ms: float) -> List[Task]:
        """
        Advances discrete time on this server:
        1. Decrements remaining execution times of running tasks.
        2. Completes finished tasks and releases their physical resources.
        3. Promotes queued tasks to running state when CPU cores become free.
        Returns list of newly completed/deadline-missed tasks.
        """
        finished_tasks = []
        still_running = []
        
        for t in self.running_tasks:
            if t.completion_timestamp_ms <= current_time_ms:
                # Task finished execution!
                self.total_allocated_cpu = max(0.0, self.total_allocated_cpu - t.cpu_required)
                self.total_allocated_mem = max(0.0, self.total_allocated_mem - t.memory_required)
                self.total_allocated_bw = max(0.0, self.total_allocated_bw - t.bandwidth_required)
                
                # Check strict SLA deadline compliance
                if t.total_completion_time_ms <= t.deadline_ms:
                    t.status = "COMPLETED"
                else:
                    t.status = "DEADLINE_MISSED"
                    
                finished_tasks.append(t)
                self.completed_tasks_history.append(t)
            else:
                t.remaining_exec_ms = max(0.0, t.completion_timestamp_ms - current_time_ms)
                still_running.append(t)
                
        self.running_tasks = still_running
        
        # Check waiting queue for admission to freed cores
        while self.task_queue and self.available_cpu >= self.task_queue[0].cpu_required:
            next_task = self.task_queue.pop(0)
            next_task.status = "RUNNING"
            self.total_allocated_cpu += next_task.cpu_required
            next_task.completion_timestamp_ms = current_time_ms + next_task.execution_time_ms
            next_task.remaining_exec_ms = next_task.execution_time_ms
            self.running_tasks.append(next_task)
            
        return finished_tasks

    def is_overloaded(self) -> bool:
        """Determines if the server is in an overloaded state (>85% utilization)."""
        effective_cpu = self.current_cpu_util + (self.total_allocated_cpu / self.total_cpu_cores) * 100.0
        return effective_cpu >= 85.0 or (self.predicted_cpu >= 88.0)

    def to_dict(self) -> dict:
        effective_cpu = min(100.0, round(self.current_cpu_util + (self.total_allocated_cpu / self.total_cpu_cores) * 100.0, 2))
        effective_mem = min(100.0, round(self.current_mem_util + (self.total_allocated_mem / self.total_memory_gb) * 100.0, 2))
        effective_bw = min(self.total_bandwidth_mbps, round(self.current_bw_util + self.total_allocated_bw, 2))
        
        status = "CRITICAL" if effective_cpu >= 85.0 else ("WARNING" if effective_cpu >= 70.0 else "HEALTHY")
        
        return {
            "server_id": self.server_id,
            "name": self.name,
            "server_type": self.server_type,
            "total_cpu": self.total_cpu_cores,
            "total_memory": self.total_memory_gb,
            "total_bandwidth": self.total_bandwidth_mbps,
            "core_frequency_ghz": self.core_frequency_ghz,
            "cpu_utilization": effective_cpu,
            "memory_utilization": effective_mem,
            "bandwidth_usage": effective_bw,
            "available_cpu": round(self.available_cpu, 2),
            "available_memory": round(self.available_memory, 2),
            "available_bandwidth": round(self.available_bandwidth, 2),
            "predicted_cpu": round(self.predicted_cpu, 2),
            "predicted_memory": round(self.predicted_mem, 2),
            "predicted_bandwidth": round(self.predicted_bw, 2),
            "forecast_steps": self.forecast_steps,
            "base_latency_ms": self.base_latency_ms,
            "active_tasks_count": len(self.running_tasks),
            "queue_length": len(self.task_queue),
            "max_queue_capacity": self.max_queue_capacity,
            "status": status
        }

class EdgeResourceManager:
    def __init__(self):
        self.servers: Dict[str, EdgeServer] = {}
        self.initialize_default_servers()

    def initialize_default_servers(self):
        """Initializes 5 heterogeneous 6G edge servers."""
        configs = [
            ("ES_1", "Micro-Edge BS", "Micro-Edge Base Station", 16.0, 32.0, 1000.0, 4.5, 3.0, 25),
            ("ES_2", "Macro-MEC Core", "Macro-MEC Core Host", 64.0, 128.0, 5000.0, 7.5, 3.4, 50),
            ("ES_3", "Vehicular RSU", "Vehicular Edge RSU", 32.0, 64.0, 2500.0, 3.8, 3.2, 35),
            ("ES_4", "Industrial 6G", "Industrial 6G Subnet Edge", 48.0, 96.0, 4000.0, 2.2, 3.2, 40),
            ("ES_5", "Femto-Edge Cell", "Femto-Edge Small Cell", 8.0, 16.0, 500.0, 9.0, 2.6, 15),
        ]
        self.servers = {cfg[0]: EdgeServer(*cfg) for cfg in configs}

    def reset(self):
        self.initialize_default_servers()

    def get_server(self, server_id: str) -> Optional[EdgeServer]:
        return self.servers.get(server_id)

    def get_all_servers(self) -> List[EdgeServer]:
        return list(self.servers.values())

    def update_server_utilization(
        self,
        server_id: str,
        cpu_util: float,
        mem_util: float,
        bw_util: float,
        pred_cpu: float = None,
        pred_mem: float = None,
        pred_bw: float = None,
        forecast_steps: list = None
    ):
        server = self.get_server(server_id)
        if server:
            server.current_cpu_util = cpu_util
            server.current_mem_util = mem_util
            server.current_bw_util = bw_util
            if pred_cpu is not None:
                server.predicted_cpu = pred_cpu
            if pred_mem is not None:
                server.predicted_mem = pred_mem
            if pred_bw is not None:
                server.predicted_bw = pred_bw
            if forecast_steps is not None:
                server.forecast_steps = forecast_steps

    def advance_all_servers(self, current_time_ms: float) -> List[Task]:
        """Advances time on all edge servers and returns all tasks that completed."""
        all_finished = []
        for server in self.servers.values():
            finished = server.advance_time(current_time_ms)
            all_finished.extend(finished)
        return all_finished
