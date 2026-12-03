// SPDX-License-Identifier: Apache-2.0
// TL100 DMA bandwidth probe: Penguin26 CHIP guest that streams Atlas DMA transfers and reads the tile PMU.
//
// Three cases run back to back (read, write, mixed; see gen_program.py). For each case the guest loads that
// case's Atlas stream with atlas-mlir's raw launch (runtime/atlas_host.c), clears and enables the tile PMU,
// brackets the launch with rdcycle, then disables and snapshots the PMU. It prints, in the formats that
// atlascc perf parses (src/atlascc/perf/pmu.py):
//
//   TL100 TRACE REGION <1|2|3> CYCLE <c>   case start (1 read, 2 write, 3 mixed)
//   TL100 TRACE REGION 0 CYCLE <c>         case end (region 0 = host time between cases)
//   ATLAS STATUS <rc> CYCLES <n>           the case window, rdcycle delta
//   ATLAS PMU <name> <value>               counters of that window
//
// between `DMA PROBE BEGIN <region> <case>` and `DMA PROBE END <region> <case>` lines (split_uart.py cuts
// the log there). UART time is the probe's largest cost (11 bits per character at 115200 baud, about
// 48k guest cycles per character), so by default a case prints every dma.* and core.* counter, plus any
// other counter that is nonzero, and states how many zero counters it left out. -DDMA_PROBE_PMU_ALL=1
// prints all 228 counters per case (about 0.47 G cycles of UART time per case).
//
// The guest checks each case itself: the PMU byte, command and transaction counts against the bytes the
// stream requests, and spot checks of the data the DMA moved. It returns 0 only if every check passes.

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/types.h>

#include "atlas_host.h"
#include "dma_probe_programs.h"

#ifndef DMA_PROBE_PMU
#define DMA_PROBE_PMU 1               /* 0: no tile PMU on this SoC (EE290SimConfig RTL) */
#endif
#ifndef DMA_PROBE_PMU_ALL
#define DMA_PROBE_PMU_ALL 0
#endif
#ifndef DMA_PROBE_TIMEOUT_CYCLES
/* Per case. A 16 MiB case slower than 0.037 B/cycle stops here, prints its PMU window (still a valid
   measurement) and ends the run, so three cases plus UART stay below FireSim's 2^31-cycle cap. */
#define DMA_PROBE_TIMEOUT_CYCLES UINT64_C(450000000)
#endif
#ifndef DMA_PROBE_POLL_SPACING
#define DMA_PROBE_POLL_SPACING 256u   /* guest cycles between completion polls */
#endif

#if DMA_PROBE_PMU
#include "tile_pmu_platform.h"
#define PMU_NAME(symbol, id, name, unit) [id] = name,
static const char *const pmu_names[TILE_PMU_COUNTER_COUNT] = {TILE_PMU_EVENTS(PMU_NAME)};
#undef PMU_NAME
static uint64_t pmu[TILE_PMU_COUNTER_COUNT];
#endif

/* atlas-npu AtlasMemMap (ScalarCore.scala): host-visible Atlas windows on Penguin26 and EE290SimConfig. */
#define ATLAS_IMEM_WINDOW UINT64_C(0x20000)
#define ATLAS_IMEM_WINDOW_BYTES 0x20000u
#define ATLAS_CSR_WINDOW UINT64_C(0x40000)
#define ATLAS_VMEM_WINDOW UINT64_C(0x20000000)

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
/* bytes / cycles in B/cycle with six decimals, integer arithmetic only */
static void rate(const char *key, uint64_t bytes, uint64_t cycles) {
  uint64_t micro = cycles ? bytes * UINT64_C(1000000) / cycles : 0;
  char frac[7];
  for (int i = 5; i >= 0; i--) { frac[i] = (char)('0' + micro % 10); micro /= 10; }
  frac[6] = 0;
  emit(" "); emit(key); emit("="); number(micro); emit("."); emit(frac);
}
static uint64_t cycles(void *unused) {
  (void)unused;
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

static uint32_t vmem_read32(uint32_t byte) { return *(volatile const uint32_t *)(uintptr_t)(ATLAS_VMEM_WINDOW + byte); }
static void vmem_write32(uint32_t byte, uint32_t v) { *(volatile uint32_t *)(uintptr_t)(ATLAS_VMEM_WINDOW + byte) = v; }
static uint64_t vmem_read64(uint32_t byte) { return vmem_read32(byte) | (uint64_t)vmem_read32(byte + 4) << 32; }
static void vmem_write64(uint32_t byte, uint64_t v) { vmem_write32(byte, (uint32_t)v); vmem_write32(byte + 4, (uint32_t)(v >> 32)); }
static uint64_t dram_read64(uint64_t a) { return *(volatile const uint64_t *)(uintptr_t)a; }
static void dram_write64(uint64_t a, uint64_t v) { *(volatile uint64_t *)(uintptr_t)a = v; }

/* Signatures: distinct per case, transfer or channel, and end of the 4 KiB block. */
static uint64_t dram_sig(unsigned region, unsigned t, unsigned end) {
  return UINT64_C(0xd3a0000000000000) | (uint64_t)region << 48 | (uint64_t)end << 44 | t;
}
static uint64_t vmem_sig(unsigned region, unsigned ch, unsigned end) {
  return UINT64_C(0x5eed000000000000) | (uint64_t)region << 48 | (uint64_t)end << 44 | (uint64_t)ch << 32 | 0x9abcdefu;
}

/* Channel lists in issue order: transfer t of a direction runs on channels[t % n]. */
static unsigned channels_of(const dma_probe_case *c, int load, unsigned *out) {
  unsigned n = 0;
  for (unsigned ch = 0; ch < DMA_PROBE_CHANNELS; ch++)
    if (((c->load_mask >> ch) & 1u) == (unsigned)load) out[n++] = ch;
  return n;
}

static void prepare(const dma_probe_case *c) {
  unsigned ch[DMA_PROBE_CHANNELS], n;
  const unsigned T = DMA_PROBE_TRANSFER_BYTES;
  /* Loads: mark the last block each load channel reads; that block is what its buffer holds at the end. */
  n = channels_of(c, 1, ch);
  for (unsigned k = 0; c->load_transfers && k < n; k++) {
    unsigned t = c->load_transfers - n + k;
    uint64_t a = c->read_base + (uint64_t)t * T;
    dram_write64(a, dram_sig(c->region, t, 0));
    dram_write64(a + T - 8, dram_sig(c->region, t, 1));
    vmem_write64(c->vmem_byte[ch[k]], 0);
    vmem_write64(c->vmem_byte[ch[k]] + T - 8, 0);
  }
  /* Stores: mark each store channel's source buffer; every block it writes carries the marks. */
  n = channels_of(c, 0, ch);
  for (unsigned k = 0; c->store_transfers && k < n; k++) {
    vmem_write64(c->vmem_byte[ch[k]], vmem_sig(c->region, ch[k], 0));
    vmem_write64(c->vmem_byte[ch[k]] + T - 8, vmem_sig(c->region, ch[k], 1));
  }
  fence();
}

static unsigned check_word(const char *what, unsigned t, uint64_t got, uint64_t want) {
  if (got == want) return 0;
  emit("DMA PROBE MISMATCH "); emit(what); field("transfer", t);
  emit(" got="); hex64(got); emit(" want="); hex64(want); emit("\n");
  return 1;
}

static unsigned verify_data(const dma_probe_case *c) {
  unsigned ch[DMA_PROBE_CHANNELS], n, bad = 0;
  const unsigned T = DMA_PROBE_TRANSFER_BYTES;
  fence();
  n = channels_of(c, 1, ch);
  for (unsigned k = 0; c->load_transfers && k < n; k++) {
    unsigned t = c->load_transfers - n + k;
    bad += check_word("load-head", t, vmem_read64(c->vmem_byte[ch[k]]), dram_sig(c->region, t, 0));
    bad += check_word("load-tail", t, vmem_read64(c->vmem_byte[ch[k]] + T - 8), dram_sig(c->region, t, 1));
  }
  n = channels_of(c, 0, ch);
  for (unsigned k = 0; c->store_transfers && k < n; k++) {
    unsigned first = k, last = c->store_transfers - n + k;
    unsigned ts[2] = {first, last};
    for (unsigned i = 0; i < 2; i++) {
      uint64_t a = c->write_base + (uint64_t)ts[i] * T;
      bad += check_word("store-head", ts[i], dram_read64(a), vmem_sig(c->region, ch[k], 0));
      bad += check_word("store-tail", ts[i], dram_read64(a + T - 8), vmem_sig(c->region, ch[k], 1));
    }
  }
  return bad;
}

#if DMA_PROBE_PMU
static int pmu_present(void) {
  uint32_t lo = tile_pmu_read32(TILE_PMU_BASE, PMU_MMIO_INFO), hi = tile_pmu_read32(TILE_PMU_BASE, PMU_MMIO_INFO + 4);
  emit("DMA PROBE PMU INFO"); field("version", PMU_INFO_VERSION(lo)); field("count", PMU_INFO_COUNT(lo));
  field("width", PMU_INFO_WIDTH(hi)); emit("\n");
  return PMU_INFO_VERSION(lo) == PMU_MMIO_VERSION && PMU_INFO_COUNT(lo) == TILE_PMU_COUNTER_COUNT &&
         PMU_INFO_WIDTH(hi) == TILE_PMU_COUNTER_BITS;
}

static int always_printed(const char *name) {
  return !strncmp(name, "dma.", 4) || !strncmp(name, "core.", 5) || !strcmp(name, "imem.observation_cycles");
}

static unsigned pmu_report(const dma_probe_case *c) {
  unsigned printed = 0, omitted = 0;
  for (unsigned i = 0; i < TILE_PMU_COUNTER_COUNT; i++) pmu[i] = tile_pmu_read_counter(TILE_PMU_BASE, i);
  for (unsigned i = 0; i < TILE_PMU_COUNTER_COUNT; i++) {
    if (!DMA_PROBE_PMU_ALL && !pmu[i] && !always_printed(pmu_names[i])) { omitted++; continue; }
    emit("ATLAS PMU "); emit(pmu_names[i]); emit(" "); number(pmu[i]); emit("\n");
    printed++;
  }
  emit("DMA PROBE PMU"); field("region", c->region); field("printed", printed); field("omitted_zero", omitted);
  emit("\n");
  /* Each transaction is one 32-byte TileLink beat (DMA.scala TileLinkAdapter: size = log2(beatBytes)). */
  const uint64_t beat = 32;
  unsigned bad = 0;
  bad += pmu[TILE_PMU_EVENT_DMA_READ_BYTES_COMPLETED] != c->read_bytes;
  bad += pmu[TILE_PMU_EVENT_DMA_WRITE_BYTES_COMPLETED] != c->write_bytes;
  bad += pmu[TILE_PMU_EVENT_DMA_COMMANDS] != (uint64_t)c->load_transfers + c->store_transfers;
  bad += pmu[TILE_PMU_EVENT_DMA_READ_TRANSACTIONS_ISSUED] != c->read_bytes / beat;
  bad += pmu[TILE_PMU_EVENT_DMA_READ_TRANSACTIONS_COMPLETED] != c->read_bytes / beat;
  bad += pmu[TILE_PMU_EVENT_DMA_WRITE_TRANSACTIONS_ISSUED] != c->write_bytes / beat;
  bad += pmu[TILE_PMU_EVENT_DMA_WRITE_TRANSACTIONS_COMPLETED] != c->write_bytes / beat;
  bad += pmu[TILE_PMU_EVENT_DMA_BEATS_COMPLETED] != (c->read_bytes + c->write_bytes) / beat;
  return bad;
}
#endif

static atlas_host host;

/* Returns the case's failure count; *fatal is set when Atlas may still be running. */
static unsigned run_case(const dma_probe_case *c, int *fatal) {
  unsigned bad = 0;
  emit("DMA PROBE BEGIN "); number(c->region); emit(" "); emit(c->name);
  field("read_bytes", c->read_bytes); field("write_bytes", c->write_bytes);
  field("transfers", (uint64_t)c->load_transfers + c->store_transfers);
  field("transfer_bytes", DMA_PROBE_TRANSFER_BYTES); field("channels", DMA_PROBE_CHANNELS);
  field("words", c->word_count); emit("\n");
  prepare(c);
  atlas_host_buffer buffers[2];
  size_t nbuf = 0;
  if (c->read_bytes) buffers[nbuf++] = (atlas_host_buffer){c->read_base, (size_t)c->read_bytes, ATLAS_HOST_DEVICE_READ};
  if (c->write_bytes) buffers[nbuf++] = (atlas_host_buffer){c->write_base, (size_t)c->write_bytes, ATLAS_HOST_DEVICE_WRITE};
  int rc = atlas_host_load_raw(&host, c->words, c->word_count);
#if DMA_PROBE_PMU
  if (!rc) {
    tile_pmu_enable(TILE_PMU_BASE, 0);
    tile_pmu_command(TILE_PMU_BASE, PMU_COMMAND_CLEAR);
    tile_pmu_enable(TILE_PMU_BASE, 1);
  }
#endif
  uint64_t begin = cycles(0), end = begin;
  if (!rc) rc = atlas_host_start(&host, buffers, nbuf);
  if (!rc) {
    for (;;) {
      rc = atlas_host_poll(&host);
      end = cycles(0);
      if (rc != ATLAS_HOST_BUSY) break;
      if (end - begin > DMA_PROBE_TIMEOUT_CYCLES) { rc = ATLAS_HOST_TIMEOUT; *fatal = 1; break; }
      while (cycles(0) - end < DMA_PROBE_POLL_SPACING) {}
    }
    if (rc == ATLAS_HOST_BAD_HALT) *fatal = 1;
  }
#if DMA_PROBE_PMU
  tile_pmu_enable(TILE_PMU_BASE, 0);
  tile_pmu_command(TILE_PMU_BASE, PMU_COMMAND_SNAPSHOT);   /* a timed-out window is still a valid measurement */
#endif
  emit("TL100 TRACE REGION "); number(c->region); emit(" CYCLE "); number(begin); emit("\n");
  emit("TL100 TRACE REGION 0 CYCLE "); number(end); emit("\n");
  emit("ATLAS STATUS "); number((uint64_t)rc); emit(" CYCLES "); number(end - begin); emit("\n");
  if (rc) {
    emit("DMA PROBE ATLAS"); field("result", (uint64_t)rc);
    field("status", host.mmio.read32(0, ATLAS_CSR_WINDOW + ATLAS_CSR_STATUS));
    field("pc", host.mmio.read32(0, ATLAS_CSR_WINDOW + ATLAS_CSR_PC)); emit("\n");
    bad++;
  }
  uint64_t rd = c->read_bytes, wr = c->write_bytes, active = 0;
#if DMA_PROBE_PMU
  unsigned pmu_bad = pmu_report(c);
  bad += pmu_bad;
  rd = pmu[TILE_PMU_EVENT_DMA_READ_BYTES_COMPLETED];
  wr = pmu[TILE_PMU_EVENT_DMA_WRITE_BYTES_COMPLETED];
  active = pmu[TILE_PMU_EVENT_DMA_ACTIVE_CYCLES];
#endif
  unsigned data_bad = rc ? 0 : verify_data(c);
  bad += data_bad;
  emit("DMA PROBE RESULT "); number(c->region); emit(" "); emit(c->name);
  field("cycles", end - begin); field("read_bytes", rd); field("write_bytes", wr);
  rate("read_B_per_cycle", rd, end - begin); rate("write_B_per_cycle", wr, end - begin);
  rate("total_B_per_cycle", rd + wr, end - begin);
#if DMA_PROBE_PMU
  field("dma_active_cycles", active); rate("total_B_per_active_cycle", rd + wr, active);
#endif
  emit(DMA_PROBE_PMU ? " bytes=pmu\n" : " bytes=requested\n");
  emit("DMA PROBE CHECK "); number(c->region); emit(" "); emit(c->name); emit(bad ? " FAIL" : " PASS");
#if DMA_PROBE_PMU
  field("pmu_mismatches", pmu_bad);
#endif
  field("data_mismatches", data_bad); emit("\n");
  emit("DMA PROBE END "); number(c->region); emit(" "); emit(c->name); emit("\n");
  return bad;
}

int main(void) {
  emit("DMA PROBE START"); field("cases", DMA_PROBE_CASES); field("bytes_per_case", DMA_PROBE_BYTES_PER_CASE);
  field("transfer_bytes", DMA_PROBE_TRANSFER_BYTES); field("channels", DMA_PROBE_CHANNELS);
  field("pmu", DMA_PROBE_PMU); field("pmu_all", DMA_PROBE_PMU_ALL); emit("\n");
  unsigned failed = 0;
  int fatal = 0;
#if DMA_PROBE_PMU
  if (!pmu_present()) {
    emit("DMA PROBE FAIL tile PMU at 0x41000 is not the 228-counter TL100 PMU\n");
    return 64;
  }
#endif
  atlas_host_map map = {ATLAS_IMEM_WINDOW, ATLAS_CSR_WINDOW, ATLAS_IMEM_WINDOW_BYTES};
  atlas_host_mmio mmio = {atlas_host_direct_read32, atlas_host_direct_write32, 0};
  atlas_host_memory memory = {0, sync_buffer, 0};
  if (atlas_host_init(&host, map, mmio, memory) != ATLAS_HOST_OK) {
    emit("DMA PROBE FAIL atlas_host_init\n");
    return 65;
  }
  for (unsigned i = 0; i < DMA_PROBE_CASES && !fatal; i++)
    if (run_case(&dma_probe_cases[i], &fatal)) failed |= 1u << i;
  emit("TL100 TRACE PROGRAM_RETURNED CYCLE "); number(cycles(0)); emit("\n");
  emit(failed || fatal ? "DMA PROBE COMPLETE FAIL" : "DMA PROBE COMPLETE PASS");
  field("failed_case_mask", failed); emit("\n");
  if (failed || fatal) return (int)(failed | (fatal ? 8u : 0u));
  emit("ATLAS COMPLETE\n");
  return 0;
}
