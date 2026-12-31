'''
Whether the rest of the box was quiet while a benchmark cell ran.

flash-ph, giotto-ph, Ripser and Ripser++ reduce on the CPU, so their times count only when other
processes left the CPUs alone during the cell. `Others` measures that per cell: the CPU time of the
whole box (its cgroup) minus that of this process and of the children it has waited for, per second
of wall time. A cell measured while the box was busy (below) is
not kept and is measured again in a later run; `scripts/gpu_queue.sh` repeats a step whose
benchmark exits with `BUSY`. (The queue's own check was one mean over a whole step: another job
that resumed for the last five minutes of a 27-minute step spoiled all of it, 2026-11-21.)

Since 2026-11-24 (agreed with the user) a cell is kept when the box's cgroup was not throttled during it (the
16-CPU quota was not exhausted, so no thread of this process waited for it) and at least `threads` + 2 CPUs
were free (`threads`: the CPU threads of the tool measured). QUEUE_CPU_OTHERS, if set, is the old fixed limit.
'''
import os
import time

FIXED = os.environ.get("QUEUE_CPU_OTHERS")                         # an explicit limit on the CPUs of other processes
BUSY = 3                                                           # exit code: some cells were not kept, run again


def _box():
    '''CPU seconds used by all processes of this box (cgroup v2, then v1); None when neither is readable.'''
    try:
        with open("/sys/fs/cgroup/cpu.stat") as f:
            for line in f:
                if line.startswith("usage_usec"):
                    return int(line.split()[1]) / 1e6
    except OSError:
        pass
    try:
        with open("/sys/fs/cgroup/cpuacct/cpuacct.usage") as f:
            return int(f.read()) / 1e9
    except OSError:
        return None


def quota():
    '''CPUs of the box's cgroup quota (cpu.max), else the CPUs the process may run on.'''
    try:
        q, period = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            return int(q) / int(period)
    except (OSError, ValueError):
        pass
    return len(os.sched_getaffinity(0))


def throttled():
    '''How many periods the box's cgroup has been throttled (the quota exhausted); None when unreadable.'''
    try:
        with open("/sys/fs/cgroup/cpu.stat") as f:
            for line in f:
                if line.startswith("nr_throttled"):
                    return int(line.split()[1])
    except OSError:
        pass
    return None


def _own():
    '''CPU seconds of this process and of the children it has waited for.'''
    t = os.times()
    return t.user + t.system + t.children_user + t.children_system


def _live(pids):
    '''CPU seconds of the given live processes (the workers of a pool: `_own` only has the children already waited for).'''
    total = 0.0
    for pid in pids:
        with open(f"/proc/{pid}/stat") as f:
            fields = f.read().rsplit(") ", 1)[1].split()           # after the name: state, ..., utime and stime at 11 and 12
        total += (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    return total


class Others:
    '''`with Others(threads) as load: ...`; afterwards load.cpus is the CPUs other processes used meanwhile
    (None when the box cannot be read), load.throttled the periods the box was throttled, and load.busy whether
    the cell is not to be kept: throttled, or fewer than threads + 2 CPUs left (or above QUEUE_CPU_OTHERS).
    `workers`: the process ids of a pool that works for this process during the cell.'''

    def __init__(self, threads: int = 1, workers=()):
        self.limit = float(FIXED) if FIXED is not None else max(1.0, quota() - threads - 2)   # a tool with every core: others at most 1
        self.workers = tuple(workers)

    def __enter__(self):
        self.start, self.box, self.own, self.at = time.perf_counter(), _box(), _own() + _live(self.workers), [int(time.time())]
        self.throttled0 = throttled()
        return self

    def __exit__(self, *error):
        wall = time.perf_counter() - self.start
        self.at.append(int(time.time()) + 1)                       # [start, end] in seconds since the epoch, stored with the cell
        box = _box()
        self.cpus = None if box is None or self.box is None or wall <= 0 else max(0.0, (box - self.box - (_own() + _live(self.workers) - self.own)) / wall)
        t = throttled()
        self.throttled = None if t is None or self.throttled0 is None else t - self.throttled0
        self.busy = self.cpus is not None and self.cpus > self.limit   # throttling is recorded only: our own default thread
        # pools exhaust the quota on an idle box, which is part of what is measured (2026-11-24)
        return False
