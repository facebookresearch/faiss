# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Blocks and threads (chapter 5): the order in which the blocks of a
combination are computed, and the Python threads that run the C++ work
(SWIG releases the GIL during the C++ calls)."""

import collections
import concurrent.futures
import os
import threading


def default_nthreads():
    """Number of CPU cores available to this process."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def block_deps(n, L):
    """For each block of a combination (blocks of 2^L groups): the number of
    blocks it depends on. Block s_hi reads its context guesses from the
    blocks s_hi ^ (1 << j) for the bits j of s_hi (one context point less),
    so it can start when they are finished."""
    return [bin(s_hi).count("1") for s_hi in range(1 << (n - L))]


def run_tasks(nthreads, tasks):
    """Run the tasks in a ThreadPoolExecutor of nthreads threads; return when
    all are done, including the ones added while running.

    A task is called as ``task(add)``; it can add more tasks with
    ``add(task)``. The first exception raised by a task is raised again here
    (the tasks not started yet are skipped).
    """
    if nthreads <= 1:
        queue = collections.deque(tasks)
        while queue:
            queue.popleft()(queue.append)
        return
    tasks = list(tasks)
    if not tasks:
        return
    lock = threading.Lock()
    all_done = threading.Event()
    # pending: tasks added and not finished. A task counts the tasks it adds
    # before it finishes, so pending reaches 0 only at the end.
    state = {"pending": len(tasks), "error": None}

    with concurrent.futures.ThreadPoolExecutor(nthreads) as pool:

        def run(task):
            try:
                if state["error"] is None:
                    task(add)
            except BaseException as e:
                with lock:
                    if state["error"] is None:
                        state["error"] = e
            finally:
                with lock:
                    state["pending"] -= 1
                    if state["pending"] == 0:
                        all_done.set()

        def add(task):
            with lock:
                state["pending"] += 1
            pool.submit(run, task)

        for task in tasks:
            pool.submit(run, task)
        all_done.wait()
    if state["error"] is not None:
        raise state["error"]
