"""
Task Definition and Stochastic 6G MEC Task Generator
Simulates URLLC (Ultra-Reliable Low-Latency Communication),
eMBB (Enhanced Mobile Broadband), and mMTC (Massive Machine-Type) workloads.
"""

import uuid
import random
from dataclasses import dataclass, field
from typing import Optional

@dataclass
class Task:
    task_id: str
    task_type: str # 'URLLC', 'eMBB', 'mMTC'
    cpu_required: float # Cores needed
    memory_required: float # GB RAM needed
    bandwidth_required: float # Mbps needed
    computation_gflops: float # Computational complexity in GFLOPs
    deadline_ms: float # Maximum allowable end-to-end delay (ms)
    priority: int # 1 (Low mMTC), 2 (Moderate eMBB), 4 (Critical URLLC)
    data_size_mb: float = 1.5 # Data payload size (MB)
    arrival_time_ms: float = 0.0
    allocated_server_id: Optional[str] = None
    scheduling_score: float = 0.0
    selection_reason: str = ""
    status: str = "PENDING" # PENDING, RUNNING, QUEUED, COMPLETED, DEADLINE_MISSED, REJECTED
    
    # Detailed Latency Breakdown (milliseconds)
    scheduling_overhead_ms: float = 0.0
    transmission_time_ms: float = 0.0
    queue_wait_time_ms: float = 0.0
    execution_time_ms: float = 0.0
    completion_time_ms: float = 0.0
    completion_timestamp_ms: float = 0.0

class TaskGenerator:
    """
    Stochastic 6G MEC Task Generator.
    Models distinct traffic classes with realistic delay and resource bounds.
    """
    def __init__(self, random_seed: int = 42):
        self.random = random.Random(random_seed)
        
    def generate_task(self, arrival_time_ms: float = 0.0) -> Task:
        """Generates a heterogeneous 6G application task."""
        rand_val = self.random.random()
        
        if rand_val < 0.35:
            # 1. URLLC (e.g. Autonomous driving vehicle telemetry, surgical robotics)
            # Ultra-low latency target: 15-35 ms, highest priority (4), small payload (0.5-2.5 MB)
            task_type = "URLLC"
            cpu = round(self.random.uniform(1.0, 3.0), 2)
            mem = round(self.random.uniform(0.5, 2.0), 2)
            bw = round(self.random.uniform(50.0, 200.0), 2)
            data_size = round(self.random.uniform(0.5, 2.5), 2)
            gflops = round(self.random.uniform(1.5, 5.0), 2)
            deadline = round(self.random.uniform(18.0, 38.0), 2)
            priority = 4
        elif rand_val < 0.70:
            # 2. eMBB (e.g. 8K AR/VR holographic streaming, real-time video analytics)
            # High bandwidth: 300-800 Mbps, large payload (10-35 MB), moderate deadline (60-150 ms)
            task_type = "eMBB"
            cpu = round(self.random.uniform(3.0, 7.5), 2)
            mem = round(self.random.uniform(4.0, 12.0), 2)
            bw = round(self.random.uniform(350.0, 850.0), 2)
            data_size = round(self.random.uniform(10.0, 35.0), 2)
            gflops = round(self.random.uniform(8.0, 22.0), 2)
            deadline = round(self.random.uniform(65.0, 150.0), 2)
            priority = 2
        else:
            # 3. mMTC (e.g. Smart city IoT sensor aggregation, environmental monitoring)
            # Low compute, low memory, high latency tolerance (100-300 ms), priority 1
            task_type = "mMTC"
            cpu = round(self.random.uniform(0.2, 1.0), 2)
            mem = round(self.random.uniform(0.1, 0.8), 2)
            bw = round(self.random.uniform(15.0, 60.0), 2)
            data_size = round(self.random.uniform(0.1, 1.0), 2)
            gflops = round(self.random.uniform(0.4, 2.0), 2)
            deadline = round(self.random.uniform(120.0, 300.0), 2)
            priority = 1
            
        task_id = f"TASK-{task_type}-{uuid.uuid4().hex[:6].upper()}"
        return Task(
            task_id=task_id,
            task_type=task_type,
            cpu_required=cpu,
            memory_required=mem,
            bandwidth_required=bw,
            data_size_mb=data_size,
            computation_gflops=gflops,
            deadline_ms=deadline,
            priority=priority,
            arrival_time_ms=arrival_time_ms
        )

    def generate_task_batch(self, count: int, start_time_ms: float = 0.0, interval_ms: float = 10.0) -> list:
        tasks = []
        curr_time = start_time_ms
        for _ in range(count):
            tasks.append(self.generate_task(arrival_time_ms=curr_time))
            curr_time += self.random.uniform(interval_ms * 0.5, interval_ms * 1.5)
        return tasks
