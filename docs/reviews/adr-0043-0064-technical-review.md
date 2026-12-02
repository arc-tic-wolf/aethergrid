# Independent Technical Review: ADR 0043 & ADR 0064

**Reviewer:** Aninda Sadman  
**Repository:** `arc-tic-wolf/aethergrid` (forked from `wycliffRotich-dev/aethergrid`)  
**Selected ADRs:**
1. **ADR 0043** — *Multi-Dimensional Best-Fit Scheduling, Not CPU-Only*
2. **ADR 0064** — *Isolate Resources by Tenant, Enforced in the Domain and the Database*

---

## 0. Background: How AetherGrid Works

AetherGrid is a **job scheduler for AI and GPU machines** built with Python 3.12, FastAPI, PostgreSQL (using raw `psycopg` SQL instead of an ORM), React/TypeScript and Docker Compose. Instead of relying on Kubernetes, it uses PostgreSQL as its single source of truth to place jobs onto machines you already own.

The system revolves around four simple concepts:
- **Nodes:** Compute machines registered with total and available CPU cores, memory (RAM) and GPU memory (VRAM). Nodes send periodic heartbeats to prove they are still online.
- **Workers:** Standalone agent processes (`scripts/run_agent.py`) that run on a node, poll the API for assigned jobs, execute the job command as a subprocess and report back whether it succeeded or failed.
- **Jobs:** Units of work submitted through the API with resource requirements (`cpu_cores`, `memory_mib`, `vram_mib`), a priority, optional labels and a command to run.
- **Leases:** Time-limited ownership locks. When a job is assigned to a worker, the worker holds a lease and must keep renewing it while the job runs. If the worker crashes and stops renewing, a background cleanup loop reclaims the job so another worker can retry it.

**How a job runs end to end:**
1. A user submits a job via `POST /jobs` using an API key.
2. Every second, one elected API server (chosen via a PostgreSQL advisory lock) runs a **scheduler loop** (`SchedulerLoopService`) that picks queued jobs in priority order, chooses a matching node (`Scheduler.select_node`) and assigns an idle worker with a new lease.
3. The worker agent polls the API, starts the command inside a small supervisor process (`job_supervisor.py`), keeps renewing its lease and reports the final result.
4. After each scheduling tick, a **reconciliation loop** (`ReconciliationLoop`) checks for dead workers, expired leases and offline nodes, returning abandoned jobs to the queue within their retry budget.

**Codebase layout:**  
The backend follows four strict layers checked by automated tests: `domain` (core rules and entities), `application` (services and background loops), `infrastructure` (PostgreSQL/SQLite/in-memory repositories) and `presentation` (FastAPI routes and auth). The team documents every major design choice in `docs/adr/` (113 ADRs so far).

---

## Executive Summary

AetherGrid is unusually disciplined about correctness rules: strict layer boundaries, lease-ID checks so stale workers cannot overwrite newer work, composite foreign keys to keep tenants separate and tested database upgrades.

Rather than summarizing the docs, I audited the actual Python and SQL code behind **ADR 0043** and **ADR 0064** to see how they hold up under real multi-GPU workloads and multi-tenant traffic. Five concrete gaps stood out:

1. **A job can get stuck forever even when an idle machine is waiting** (`scheduler.py`, `scheduler_loop_service.py`, `assign_worker_service.py`).
2. **CPU-only jobs can steal space on expensive GPU machines and single-number VRAM math can cause CUDA out-of-memory crashes** (`scheduler.py`, `resource_requirements.py`, `node.py`).
3. **Every 1-second tick reads the entire `jobs` table into Python memory and saves node and job updates in separate transactions** (`scheduler_loop_service.py`, `postgres_job_repository.py`).
4. **One busy tenant can slow down every other tenant through shared rate limits and a single global job queue** (`rate_limiter_service.py`, `scheduler_loop_service.py`, `postgres_lease_repository.py`).
5. **Lease expiry relies on each server's local clock instead of PostgreSQL's clock and killing a Linux process group does not verify GPU health after a crash** (`postgres_lease_repository.py`, `job_execution_service.py`, `job_supervisor.py`).

---

## 1. Deep Dive: ADR 0043 — Multi-Dimensional Best-Fit Scheduling

### What ADR 0043 Does (and What Works Well)
Originally, AetherGrid picked the best node by looking only at leftover CPU cores. ADR 0043 fixed that in `Scheduler._fit_score()` (`app/domain/services/scheduler.py:46-85`): for each resource a job asks for (CPU, RAM or VRAM), it calculates `(available - requested) / total_capacity` and adds them up. The node with the lowest score (tightest fit) wins.
- **Strength:** Dividing by each node's total capacity keeps memory (thousands of MiB) from drowning out CPU cores (small integers).
- **Strength:** Keeping this logic in the domain layer means scheduling behaves the same regardless of database backend.

### Engineering Weaknesses & Decisions to Challenge

#### 1.1 CPU-Only Jobs Can Land on Scarce GPU Nodes
ADR 0043 deliberately ignores a node's VRAM when a job asks for `vram_mib == 0` (tested in `tests/domain/test_scheduler_best_fit.py:136-181`).

In a real AI cluster that mixes cheap CPU-only servers with expensive GPU servers (for example, 80 GiB H100 nodes), this backfires:
- Suppose a GPU server has slightly less free CPU or RAM than an empty CPU-only server.
- Because VRAM is ignored for a CPU-only job, `_fit_score()` gives the GPU server a *better* (lower) score.
- The CPU-only job gets placed on the GPU server, eats up its CPU and RAM and blocks future GPU jobs that need those CPU cores and RAM to feed the GPU.

**Improvement:** When a job asks for `0` VRAM, penalize nodes that have GPUs (`node.capacity.vram_mib > 0`) so CPU-only work prefers CPU-only nodes unless no CPU nodes are free (or add explicit GPU node labels/restrictions).

#### 1.2 Cheap Resources (CPU & RAM) Can Outvote the Expensive Resource (VRAM)
In `app/domain/services/scheduler.py:68-85`, CPU, RAM and VRAM all have the same weight (`1.0`). Look at a job asking for `4 CPU, 16 GiB RAM, 16 GiB VRAM`:
- **Node A (perfect VRAM fit):** leaves `0%` VRAM, `50%` CPU, `50%` RAM → total score = `1.0`.
- **Node B (wastes 40% VRAM):** leaves `40%` VRAM, `10%` CPU, `10%` RAM → total score = `0.6`.

Node B wins (`0.6 < 1.0`) even though Node A packed VRAM cleanly with zero waste, because two cheap resources (CPU + RAM) outvote the one scarce resource (VRAM).

**Improvement:** Give VRAM a higher weight than CPU and RAM (or weight each resource by how scarce it is across the cluster).

#### 1.3 Treating VRAM as One Number Breaks on Multi-GPU Machines
`ResourceRequirements` (`app/domain/value_objects/resource_requirements.py:20-22`) stores GPU capacity as one integer: `vram_mib`. On a real multi-GPU server (for example, 4 GPUs with 24 GiB each = 96 GiB total):
- **False fits that crash with CUDA OOM:** `Node.can_host()` (`app/domain/entities/node.py:151-163`) sees 96 GiB total and allows a single-GPU job asking for 40 GiB. Or if two GPUs each have 8 GiB free (`8 + 8 = 16 GiB`), it allows a third 16 GiB job — even though CUDA cannot merge 8 GiB from GPU 0 and 8 GiB from GPU 1 into one 16 GiB block.
- **No actual GPU locking or resource limits:** Neither `JobExecutionService` (`app/application/services/job_execution_service.py`) nor `job_supervisor.py` (`app/application/services/job_supervisor.py:44-68`) sets `CUDA_VISIBLE_DEVICES` or container/Linux resource limits. A job that asked for 8 GiB VRAM can still grab all 80 GiB on the machine.
- **No multi-node jobs:** Distributed LLM training or multi-node inference needs several machines reserved together (all or nothing). Right now, the scheduler only places one job onto one node.

#### 1.4 Real Code Bug: Best-Fit + Busy Worker Causes Infinite Retries and Starvation
Tracing `SchedulerLoopService.execute()` (`app/application/services/scheduler_loop_service.py:60-122`) together with `AssignWorkerService.execute()` (`app/application/services/assign_worker_service.py:51-154`) shows a concrete bug:
1. `Scheduler.select_node()` only checks whether a node has enough free CPU, RAM and VRAM — it **does not check whether that node has an `IDLE` worker**.
2. Because each node normally runs one worker, once Node A's worker is `BUSY` on Job 1, Node A's leftover capacity looks *tighter* than an empty Node B whose worker is `IDLE`.
3. On every 1-second tick, `SchedulerLoopService` picks Node A, reserves its resources, saves Node A to Postgres, saves Job 2 as `SCHEDULED`, writes a `JobScheduled` event, calls `AssignWorkerService`, gets `NoAvailableNodeError`, rolls everything back, saves both rows again and writes a `JobUnscheduled` event.
4. **Result:** Job 2 **never gets placed on idle Node B**, while spamming **6 database writes and 2 events per second** until Job 1 finishes.

#### 1.5 Slow Full-Table Scans & Crash-Time Capacity Leaks
- **Reading the entire `jobs` table every second:** `SchedulerLoopService.execute()` (`scheduler_loop_service.py:53`) calls `PostgresJobRepository.list_across_tenants()`, which runs `SELECT * FROM jobs` (`postgres_job_repository.py:162-169`) with no `WHERE status = 'QUEUED'` and no `LIMIT`. Every old completed or failed job from every tenant gets loaded into Python memory on every tick.
- **Repeated worker scans (N+1):** Inside the `for job in queued_jobs:` loop, `AssignWorkerService.execute()` (`assign_worker_service.py:64`) calls `worker_repository.list_across_tenants()` again for every single queued job.
- **Non-atomic saves:** Saving the updated node (`scheduler_loop_service.py:77`) and saving the scheduled job (`scheduler_loop_service.py:81`) happen in separate database transactions. If the server crashes between those two calls, the node's `available` capacity stays reduced permanently because it is stored as a counter rather than recalculated from active leases.

---
