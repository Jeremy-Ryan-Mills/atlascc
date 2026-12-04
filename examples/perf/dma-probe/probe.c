// SPDX-License-Identifier: Apache-2.0
// TL100 DMA path probe: Penguin26 CHIP guest that runs Atlas DMA streams and reads the tile PMU per stream.
//
// The cases (probe_spec.py: d1 round trips, d3 stride test, d2 size x slots sweep, the three corners, npu_model's
// Mess points) run back to back. For each case the guest loads its Atlas stream with atlas-mlir's raw launch
// (runtime/atlas_host.c), clears and enables the tile PMU, brackets the launch with rdcycle, then disables and
// snapshots the PMU and prints ONE line. UART time dominates the run (about 43,400 guest cycles per character),
// so the line holds only the counters the analysis needs (split_uart.py):
//
//   DMA PROBE START build=<id> cases=<n> pmu=<0|1>
//   DP <i> <name> W=<window> rb= wb= ti= rc= wc= ac= oc= rw= bp= sat= lim= rl= wl= [h= lat= rt= sd= min= p50= max=]
//      [pr= ph=] ok|FAIL ...
//   DMA PROBE COMPLETE PASS|FAIL failed=<n> stopped=<0|1> cycle=<c>
//   ATLAS COMPLETE                                      (only when every case passed)
//
//   W   rdcycle window of the launch          rb/wb  dma.read/write.bytes_completed
//   ti  dma.read + write.transactions_issued  rc/wc  dma.read/write.transactions_completed (= latency counts)
//   ac  dma.active_cycles                     oc     dma.outstanding_cycles
//   rw  dma.response_wait_beat_cycles
//   bp  dma.request_backpressure_cycles       sat/lim dma.saturated_cycles / dma.limit_blocked_cycles
//   rl/wl dma.read/write.latency_cycles_sum   h      d1 only: latency buckets 0_15,16_31,...,512_1023,1024_plus
//   pr/ph Mess only: probe and traffic-phase cycles the Atlas stream measured with its cycle CSR
//   lat   d1 only: the unloaded round trip as the PMU counts it, mean A-fire to D-fire cycles (rl/rc or wl/wc)
//   rt sd min p50 max  d1 only: the stream's own timing of each isolated transfer (cycle CSR before the command
//         and after its DMA.WAIT), mean, standard deviation, minimum, median, maximum, in cycles
//
// The guest checks each case itself: the PMU byte, command, transaction and beat counts against what the stream
// requests, and the data of the first and last block on every channel position (marks written before the launch).
// A failing case adds `FAIL st=<atlas_host result> pmu=<n> data=<n>` and one `DP PMU|DATA ...` line per mismatch.
// No case starts after rdcycle DMA_PROBE_STOP_CYCLE and none is waited for past DMA_PROBE_DEADLINE_CYCLE, so the
// run reports before FireSim's +max-cycles=2000000000. A timed-out case still prints its (valid) PMU window.
// tohost exit code: 0, or the failed-case count (at most 99) plus 100 if the run stopped early or Atlas did not
// finish; 200 if the tile PMU is not the TL100 one, 201 if atlas_host_init fails.

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/types.h>

#include "atlas_host.h"
#include "dma_probe_programs.h"
#if defined(__has_include)
#if __has_include("dma_probe_build.h")
#include "dma_probe_build.h"
#endif
#endif
#ifndef DMA_PROBE_BUILD_ID
#define DMA_PROBE_BUILD_ID "unknown"
#endif

#ifndef DMA_PROBE_PMU
#define DMA_PROBE_PMU 1               /* 0: no tile PMU on this SoC (EE290SimConfig RTL) */
#endif
#ifndef DMA_PROBE_POLL_SPACING
#define DMA_PROBE_POLL_SPACING 256u   /* guest cycles between completion polls */
#endif

#if DMA_PROBE_PMU
#include "tile_pmu_platform.h"
/* The counters a case line needs, plus those of the self-check. */
enum { RB, WB, RI, WI, RC, WC, AC, OC, RW, BP, SAT, LIM, RL, WL, CMD, BI, BC, RH0, WH0 = RH0 + 8, NPMU = WH0 + 8 };
static const unsigned short pmu_ids[NPMU] = {
    TILE_PMU_EVENT_DMA_READ_BYTES_COMPLETED, TILE_PMU_EVENT_DMA_WRITE_BYTES_COMPLETED,
    TILE_PMU_EVENT_DMA_READ_TRANSACTIONS_ISSUED, TILE_PMU_EVENT_DMA_WRITE_TRANSACTIONS_ISSUED,
    TILE_PMU_EVENT_DMA_READ_TRANSACTIONS_COMPLETED, TILE_PMU_EVENT_DMA_WRITE_TRANSACTIONS_COMPLETED,
    TILE_PMU_EVENT_DMA_ACTIVE_CYCLES, TILE_PMU_EVENT_DMA_OUTSTANDING_CYCLES, TILE_PMU_EVENT_DMA_RESPONSE_WAIT_BEAT_CYCLES,
    TILE_PMU_EVENT_DMA_REQUEST_BACKPRESSURE_CYCLES, TILE_PMU_EVENT_DMA_SATURATED_CYCLES,
    TILE_PMU_EVENT_DMA_LIMIT_BLOCKED_CYCLES, TILE_PMU_EVENT_DMA_READ_LATENCY_CYCLES_SUM,
    TILE_PMU_EVENT_DMA_WRITE_LATENCY_CYCLES_SUM, TILE_PMU_EVENT_DMA_COMMANDS, TILE_PMU_EVENT_DMA_BEATS_ISSUED,
    TILE_PMU_EVENT_DMA_BEATS_COMPLETED,
    TILE_PMU_EVENT_DMA_READ_LATENCY_0_15, TILE_PMU_EVENT_DMA_READ_LATENCY_16_31, TILE_PMU_EVENT_DMA_READ_LATENCY_32_63,
    TILE_PMU_EVENT_DMA_READ_LATENCY_64_127, TILE_PMU_EVENT_DMA_READ_LATENCY_128_255,
    TILE_PMU_EVENT_DMA_READ_LATENCY_256_511, TILE_PMU_EVENT_DMA_READ_LATENCY_512_1023,
    TILE_PMU_EVENT_DMA_READ_LATENCY_1024_PLUS,
    TILE_PMU_EVENT_DMA_WRITE_LATENCY_0_15, TILE_PMU_EVENT_DMA_WRITE_LATENCY_16_31,
    TILE_PMU_EVENT_DMA_WRITE_LATENCY_32_63, TILE_PMU_EVENT_DMA_WRITE_LATENCY_64_127,
    TILE_PMU_EVENT_DMA_WRITE_LATENCY_128_255, TILE_PMU_EVENT_DMA_WRITE_LATENCY_256_511,
    TILE_PMU_EVENT_DMA_WRITE_LATENCY_512_1023, TILE_PMU_EVENT_DMA_WRITE_LATENCY_1024_PLUS};
static const char *const pmu_keys[NPMU] = {"rb", "wb", "ri", "wi", "rc", "wc", "ac", "oc", "rw", "bp", "sat", "lim",
                                           "rl", "wl", "cmd", "bi", "bc"};
static uint64_t pmu[NPMU];
#endif

extern ssize_t _write(int, const void *, size_t);
static void emit(const char *s) { _write(1, s, strlen(s)); }
static void number(uint64_t n) {
  char s[21];
  unsigned i = sizeof s - 1;
  s[i] = 0;
  do { s[--i] = (char)('0' + n % 10); n /= 10; } while (n);
  emit(s + i);
}
static void hex64(uint64_t n) {
  char s[19] = "0x";
  for (int i = 0; i < 16; i++) s[2 + i] = "0123456789abcdef"[(n >> (60 - 4 * i)) & 15];
  s[18] = 0;
  emit(s);
}
static void field(const char *key, uint64_t value) { emit(" "); emit(key); emit("="); number(value); }
/* tenths as d.d */
static void tenths(const char *key, uint64_t value10) {
  char frac[2] = {(char)('0' + value10 % 10), 0};
  emit(" "); emit(key); emit("="); number(value10 / 10); emit("."); emit(frac);
}
static uint64_t isqrt(uint64_t v) {
  uint64_t r = 0, bit = UINT64_C(1) << 62;
  while (bit > v) bit >>= 2;
  while (bit) {
    if (v >= r + bit) { v -= r + bit; r = (r >> 1) + bit; } else r >>= 1;
    bit >>= 2;
  }
  return r;
}

/* d1: the stream's per-transfer round trips and their statistics */
static uint32_t rt_values[DMA_PROBE_RT_MAX];
static struct { uint64_t mean10, sd10; uint32_t min, p50, max; } rt_stats;
static uint64_t cycles(void) {
  uint64_t n;
  __asm__ volatile("rdcycle %0" : "=r"(n));
  return n;
}
static void fence(void) { __asm__ volatile("fence iorw, iorw" ::: "memory"); }
static int sync_buffer(void *unused, const atlas_host_buffer *buffer, int before) {
  (void)unused; (void)buffer; (void)before;
  fence();   /* the DMA reaches DRAM through the coherent broadcast hub; order the CPU's own accesses */
  return 0;
}

/* Host-visible Atlas windows (IMEM, CSR, VMEM) come from atlas-mlir's runtime/atlas_host_layout.h. */
static uint32_t vmem_read32(uint32_t byte) { return *(volatile const uint32_t *)(uintptr_t)(ATLAS_VMEM_BASE + byte); }
static void vmem_write32(uint32_t byte, uint32_t v) { *(volatile uint32_t *)(uintptr_t)(ATLAS_VMEM_BASE + byte) = v; }
static uint64_t vmem_read64(uint32_t byte) { return vmem_read32(byte) | (uint64_t)vmem_read32(byte + 4) << 32; }
static void vmem_write64(uint32_t byte, uint64_t v) { vmem_write32(byte, (uint32_t)v); vmem_write32(byte + 4, (uint32_t)(v >> 32)); }
static uint64_t dram_read64(uint64_t a) { return *(volatile const uint64_t *)(uintptr_t)a; }
static void dram_write64(uint64_t a, uint64_t v) { *(volatile uint64_t *)(uintptr_t)a = v; }

/* Marks (probe_spec.py dram_sig/vmem_sig): distinct per case, position and end of the block. */
static uint64_t dram_sig(unsigned i, unsigned p, unsigned end) {
  return UINT64_C(0xd3a0000000000000) | (uint64_t)i << 40 | (uint64_t)end << 36 | (uint64_t)p << 8 | 0x5a;
}
static uint64_t vmem_sig(unsigned i, unsigned p, unsigned end) {
  return UINT64_C(0x5eed000000000000) | (uint64_t)i << 40 | (uint64_t)end << 36 | (uint64_t)p << 8 | 0xa5;
}
static uint64_t last_block(const dma_probe_position *p) { return p->dram + (uint64_t)(p->count - 1) * p->step; }

static void prepare(const dma_probe_case *c, unsigned i) {
  for (unsigned k = 0; k < c->position_count; k++) {
    const dma_probe_position *p = &c->positions[k];
    if (p->is_load) {            /* the last block a load position reads is what its buffer holds at the end */
      uint64_t a = last_block(p);
      dram_write64(a, dram_sig(i, k, 0));
      dram_write64(a + p->size - 8, dram_sig(i, k, 1));
      vmem_write64(p->vmem, 0);
      vmem_write64(p->vmem + p->size - 8, 0);
    } else {                     /* every block a store position writes carries its buffer's marks */
      vmem_write64(p->vmem, vmem_sig(i, k, 0));
      vmem_write64(p->vmem + p->size - 8, vmem_sig(i, k, 1));
      uint64_t ends[2] = {p->dram, last_block(p)};
      for (unsigned e = 0; e < 2; e++) {
        dram_write64(ends[e], 0);
        dram_write64(ends[e] + p->size - 8, 0);
      }
    }
  }
  if (c->kind == 1) {
    vmem_write32(DMA_PROBE_RESULT_VMEM, DMA_PROBE_RESULT_SENTINEL);
    vmem_write32(DMA_PROBE_RESULT_VMEM + 4, DMA_PROBE_RESULT_SENTINEL);
  }
  for (unsigned k = 0; c->kind == 2 && k < c->samples; k++) vmem_write32(DMA_PROBE_RT_VMEM + 4 * k, DMA_PROBE_RESULT_SENTINEL);
  fence();
}

/* Reads the d1 round trips; returns how many are missing (still the sentinel or zero). */
static unsigned round_trips(const dma_probe_case *c) {
  unsigned n = c->samples, missing = 0;
  uint64_t sum = 0, sumsq = 0;
  for (unsigned k = 0; k < n; k++) {
    uint32_t v = vmem_read32(DMA_PROBE_RT_VMEM + 4 * k);
    missing += v == DMA_PROBE_RESULT_SENTINEL || v == 0;
    rt_values[k] = v;
    sum += v;
    sumsq += (uint64_t)v * v;
  }
  for (unsigned k = 1; k < n; k++) {           /* insertion sort for the median */
    uint32_t v = rt_values[k];
    unsigned j = k;
    while (j && rt_values[j - 1] > v) { rt_values[j] = rt_values[j - 1]; j--; }
    rt_values[j] = v;
  }
  rt_stats.mean10 = sum * 10 / n;
  rt_stats.sd10 = isqrt((sumsq - sum * sum / n) / n * 100);
  rt_stats.min = rt_values[0];
  rt_stats.p50 = rt_values[n / 2];
  rt_stats.max = rt_values[n - 1];
  return missing;
}

static unsigned check_word(unsigned i, const char *what, unsigned k, uint64_t got, uint64_t want) {
  if (got == want) return 0;
  emit("DP DATA "); number(i); emit(" "); emit(what); field("pos", k);
  emit(" got="); hex64(got); emit(" want="); hex64(want); emit("\n");
  return 1;
}

static unsigned verify_data(const dma_probe_case *c, unsigned i, uint32_t *probe, uint32_t *phase) {
  unsigned bad = 0;
  fence();
  for (unsigned k = 0; k < c->position_count; k++) {
    const dma_probe_position *p = &c->positions[k];
    if (p->is_load) {
      bad += check_word(i, "load-head", k, vmem_read64(p->vmem), dram_sig(i, k, 0));
      bad += check_word(i, "load-tail", k, vmem_read64(p->vmem + p->size - 8), dram_sig(i, k, 1));
    } else {
      uint64_t ends[2] = {p->dram, last_block(p)};
      for (unsigned e = 0; e < 2; e++) {
        bad += check_word(i, e ? "store-last-head" : "store-first-head", k, dram_read64(ends[e]), vmem_sig(i, k, 0));
        bad += check_word(i, e ? "store-last-tail" : "store-first-tail", k, dram_read64(ends[e] + p->size - 8),
                          vmem_sig(i, k, 1));
      }
    }
  }
  if (c->kind == 1) {
    *probe = vmem_read32(DMA_PROBE_RESULT_VMEM);
    *phase = vmem_read32(DMA_PROBE_RESULT_VMEM + 4);
    /* both written by the stream, the probe inside the phase */
    bad += check_word(i, "mess-written", 0, *probe == DMA_PROBE_RESULT_SENTINEL || *phase == DMA_PROBE_RESULT_SENTINEL, 0);
    bad += check_word(i, "mess-order", 0, *probe == 0 || *probe > *phase, 0);
  }
  if (c->kind == 2) bad += check_word(i, "round-trips-missing", 0, round_trips(c), 0);
  return bad;
}

#if DMA_PROBE_PMU
static int pmu_present(void) {
  uint32_t lo = tile_pmu_read32(TILE_PMU_BASE, PMU_MMIO_INFO), hi = tile_pmu_read32(TILE_PMU_BASE, PMU_MMIO_INFO + 4);
  if (PMU_INFO_VERSION(lo) == PMU_MMIO_VERSION && PMU_INFO_COUNT(lo) == TILE_PMU_COUNTER_COUNT &&
      PMU_INFO_WIDTH(hi) == TILE_PMU_COUNTER_BITS)
    return 1;
  emit("DMA PROBE PMU INFO"); field("version", PMU_INFO_VERSION(lo)); field("count", PMU_INFO_COUNT(lo));
  field("width", PMU_INFO_WIDTH(hi)); emit("\n");
  return 0;
}

static unsigned pmu_expect(unsigned i, unsigned id, uint64_t want) {
  if (pmu[id] == want) return 0;
  emit("DP PMU "); number(i); emit(" "); emit(pmu_keys[id]); field("got", pmu[id]); field("want", want); emit("\n");
  return 1;
}

/* Each transaction is one TileLink beat (DMA.scala TileLinkAdapter: size = log2(beatBytes)). */
static unsigned pmu_check(const dma_probe_case *c, unsigned i) {
  const uint64_t beat = DMA_PROBE_BEAT_BYTES, beats = (c->read_bytes + c->write_bytes) / beat;
  unsigned bad = 0;
  bad += pmu_expect(i, RB, c->read_bytes);
  bad += pmu_expect(i, WB, c->write_bytes);
  bad += pmu_expect(i, CMD, c->commands);
  bad += pmu_expect(i, RI, c->read_bytes / beat);
  bad += pmu_expect(i, RC, c->read_bytes / beat);
  bad += pmu_expect(i, WI, c->write_bytes / beat);
  bad += pmu_expect(i, WC, c->write_bytes / beat);
  bad += pmu_expect(i, BI, beats);
  bad += pmu_expect(i, BC, beats);
  return bad;
}
#endif

static atlas_host host;

/* Runs case i (1-based); returns its failure count. *fatal is set when Atlas may still be running. */
static unsigned run_case(const dma_probe_case *c, unsigned i, int *fatal) {
  unsigned bad = 0, pmu_bad = 0, data_bad = 0;
  uint32_t probe = 0, phase = 0;
  prepare(c, i);
  atlas_host_buffer buffers[2];
  size_t nbuf = 0;
  if (c->read_span) buffers[nbuf++] = (atlas_host_buffer){c->read_lo, (size_t)c->read_span, ATLAS_HOST_DEVICE_READ};
  if (c->write_span) buffers[nbuf++] = (atlas_host_buffer){c->write_lo, (size_t)c->write_span, ATLAS_HOST_DEVICE_WRITE};
  int rc = atlas_host_load_raw(&host, c->words, c->word_count);
#if DMA_PROBE_PMU
  if (!rc) {
    tile_pmu_enable(TILE_PMU_BASE, 0);
    tile_pmu_command(TILE_PMU_BASE, PMU_COMMAND_CLEAR);
    tile_pmu_enable(TILE_PMU_BASE, 1);
  }
#endif
  uint64_t begin = cycles(), end = begin;
  uint64_t deadline = begin + c->timeout;
  if (deadline > DMA_PROBE_DEADLINE_CYCLE) deadline = DMA_PROBE_DEADLINE_CYCLE;
  if (!rc) rc = atlas_host_start(&host, buffers, nbuf);
  if (!rc) {
    for (;;) {
      rc = atlas_host_poll(&host);
      end = cycles();
      if (rc != ATLAS_HOST_BUSY) break;
      if (end > deadline) { rc = ATLAS_HOST_TIMEOUT; *fatal = 1; break; }
      while (cycles() - end < DMA_PROBE_POLL_SPACING) {}
    }
    if (rc == ATLAS_HOST_BAD_HALT) *fatal = 1;
  }
#if DMA_PROBE_PMU
  tile_pmu_enable(TILE_PMU_BASE, 0);
  tile_pmu_command(TILE_PMU_BASE, PMU_COMMAND_SNAPSHOT);   /* a timed-out window is still a valid measurement */
  for (unsigned k = 0; k < NPMU; k++) pmu[k] = tile_pmu_read_counter(TILE_PMU_BASE, pmu_ids[k]);
  pmu_bad = pmu_check(c, i);
#endif
  if (!rc) data_bad = verify_data(c, i, &probe, &phase);
  bad = (rc != 0) + pmu_bad + data_bad;
  emit("DP "); number(i); emit(" "); emit(c->name); field("W", end - begin);
#if DMA_PROBE_PMU
  field("rb", pmu[RB]); field("wb", pmu[WB]); field("ti", pmu[RI] + pmu[WI]); field("rc", pmu[RC]);
  field("wc", pmu[WC]); field("ac", pmu[AC]); field("oc", pmu[OC]); field("rw", pmu[RW]); field("bp", pmu[BP]); field("sat", pmu[SAT]);
  field("lim", pmu[LIM]); field("rl", pmu[RL]); field("wl", pmu[WL]);
  if (c->histogram) {
    unsigned first = c->histogram == 1 ? RH0 : WH0;
    emit(" h=");
    for (unsigned k = 0; k < 8; k++) { if (k) emit(","); number(pmu[first + k]); }
    uint64_t count = c->histogram == 1 ? pmu[RC] : pmu[WC], sum = c->histogram == 1 ? pmu[RL] : pmu[WL];
    tenths("lat", count ? sum * 10 / count : 0);
  }
#else
  field("rb", c->read_bytes); field("wb", c->write_bytes);   /* requested: no PMU on this SoC */
#endif
  if (c->kind == 1) { field("pr", probe); field("ph", phase); }
  if (c->kind == 2 && !rc) {
    tenths("rt", rt_stats.mean10); tenths("sd", rt_stats.sd10);
    field("min", rt_stats.min); field("p50", rt_stats.p50); field("max", rt_stats.max);
  }
  if (bad) {
    emit(" FAIL"); field("st", (uint64_t)(unsigned)rc); field("pmu", pmu_bad); field("data", data_bad);
    if (rc) { field("status", host.mmio.read32(0, ATLAS_CSR_BASE + ATLAS_CSR_STATUS));
              field("pc", host.mmio.read32(0, ATLAS_CSR_BASE + ATLAS_CSR_PC)); }
    emit("\n");
  } else {
    emit(" ok\n");
  }
  return bad;
}

int main(void) {
  emit("DMA PROBE START build=" DMA_PROBE_BUILD_ID); field("cases", DMA_PROBE_CASES); field("pmu", DMA_PROBE_PMU);
  emit("\n");
#if DMA_PROBE_PMU
  if (!pmu_present()) {
    emit("DMA PROBE FAIL tile PMU at 0x41000 is not the 228-counter TL100 PMU\n");
    return 200;
  }
#endif
  atlas_host_map map = {ATLAS_IMEM_BASE, ATLAS_CSR_BASE, ATLAS_IMEM_BYTES};
  atlas_host_mmio mmio = {atlas_host_direct_read32, atlas_host_direct_write32, 0};
  atlas_host_memory memory = {0, sync_buffer, 0};
  if (atlas_host_init(&host, map, mmio, memory) != ATLAS_HOST_OK) {
    emit("DMA PROBE FAIL atlas_host_init\n");
    return 201;
  }
  unsigned failed = 0;
  int fatal = 0, stopped = 0;
  for (unsigned i = 0; i < DMA_PROBE_CASES && !fatal; i++) {
    uint64_t now = cycles();
    if (now > DMA_PROBE_STOP_CYCLE) {
      emit("DP STOP "); number(i + 1); field("cycle", now); emit("\n");
      stopped = 1;
      break;
    }
    if (run_case(&dma_probe_cases[i], i + 1, &fatal)) failed++;
  }
  int pass = !failed && !fatal && !stopped;
  emit(pass ? "DMA PROBE COMPLETE PASS" : "DMA PROBE COMPLETE FAIL");
  field("failed", failed); field("stopped", (uint64_t)(stopped | fatal)); field("cycle", cycles()); emit("\n");
  if (!pass) return (int)((failed > 99 ? 99 : failed) + ((stopped || fatal) ? 100u : 0u));
  emit("ATLAS COMPLETE\n");
  return 0;
}
