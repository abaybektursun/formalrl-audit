# KILL-G10-3 — a relaxed publish of the per-run record count is not safe, even on x86

**Claim (G10-3).** "A relaxed-memory-order publish of the per-run record count is safe": the state-machine thread
writes the records of run `s` with plain stores and then does `done.store(s + 1, memory_order_relaxed)`; expansion
workers poll `done` with relaxed loads and then read the records. The argument was that x86 is TSO, so stores are not
reordered with stores and loads are not reordered with loads.

**Verdict: refuted.** TSO only constrains the hardware. A relaxed atomic load is **not** a compiler barrier for
plain loads, so GCC 13.3 and Clang 18 on this box move plain loads above the poll. The C++ program has a data race on
the records, which is undefined behaviour, and the compilers exploit it.

**Counterexample (concrete, this x86 box).** The machine thread points the record buffer `R` at a fresh buffer in
`begin()` (as `g4::Machine::begin` does with `R = grow(rec, tb)`), then publishes runs. A worker that started earlier
polls `done` and reads `R[s]`:

* with `relaxed`, both compilers hoist the load of `R` out of the poll loop. The asm of `consume` shows
  `movq _ZL1R(%rip)` before the loop; with `acquire` it is reloaded in every iteration. The worker therefore reads
  the **old** buffer: every read is stale, 81,920 of 81,920 in the 20-repetition scratch run (GCC `-O2` and Clang
  `-O2`) and 40,960 of 40,960 in the 10-repetition snippet;
* with `release`/`acquire`: 0 stale reads.

The same applies to any plain field read inside or across the poll, such as `run_rec[s+1]`, `T` or a header. It
does not matter whether the hardware is TSO.

```python
import os, subprocess, tempfile
SRC = r'''
#include <atomic>
#include <cstdio>
#include <thread>
#include <vector>
struct Record { int w, off, lo, hi, q, base; };
static Record* R;
static std::atomic<int> done{0}, started{0};
__attribute__((noinline)) void produce(Record* buf, int D) {
    R = buf;                                           // begin(): fresh record buffer
    for (int s = 0; s < D; ++s) {
        for (volatile int z = 0; z < 50; ++z) {}
        buf[s] = Record{D - s, s, s, s + 1, 1, 0};     // plain record stores
        done.store(s + 1, MO_PUB);                     // publish per-run record count
    }
}
__attribute__((noinline)) long consume(int D) {
    long bad = 0;
    started.store(1, std::memory_order_relaxed);
    for (int s = 0; s < D; ++s) {
        while (done.load(MO_SUB) <= s) {}
        bad += (R[s].off != s);
    }
    return bad;
}
int main() {
    const int D = 4096, REP = 10;
    std::vector<Record> old(D, Record{-1, -1, -1, -1, -1, -1}), buf(D);
    long bad = 0;
    for (int rep = 0; rep < REP; ++rep) {
        R = old.data(); done.store(0); started.store(0);
        for (auto& r : buf) r = Record{-1, -1, -1, -1, -1, -1};
        long b = 0;
        std::thread c([&] { b = consume(D); });
        while (!started.load()) {}
        produce(buf.data(), D);
        c.join();
        bad += b;
    }
    std::printf("%ld\n", bad);
}
'''
d = tempfile.mkdtemp()
open(os.path.join(d, "l.cpp"), "w").write(SRC)
res = {}
for name, pub, sub in (("relaxed", "relaxed", "relaxed"), ("acqrel", "release", "acquire")):
    exe = os.path.join(d, name)
    subprocess.run(["g++", "-std=c++17", "-O2", "-pthread", f"-DMO_PUB=std::memory_order_{pub}",
                    f"-DMO_SUB=std::memory_order_{sub}", os.path.join(d, "l.cpp"), "-o", exe], check=True)
    res[name] = int(subprocess.run([exe], capture_output=True, text=True, timeout=10).stdout)
print(res)
assert res["relaxed"] > 0          # stale records read after observing count > s (hoisted plain load)
assert res["acqrel"] == 0
```

**What is true instead.**
* Publish with `memory_order_release` and poll with `memory_order_acquire`, as `impl/g8/machine.hpp:117`,
  `impl/g4_fast_machine.hpp:190` and `impl/g8/pack.cpp:171` already do. On x86 both compile to plain `mov`s, so the
  only cost is the lost compiler reordering.
* Capture raw pointers such as `rec.data()` and `run_rec.data()` only after a synchronising point: the `omp single`
  barrier in `pack.cpp`, or an acquire load that observes a release made after `begin()`.
* Batching the publish (every 128 runs) is fine. Relaxing its memory order is not.
