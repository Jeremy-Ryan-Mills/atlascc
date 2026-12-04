# Artifacts

Compiled Atlas programs and the runs measured on them, used by name (`@NAME`) in every `atlascc perf` command. This
folder holds only what we wrote: a manifest per artifact and a `run.json` per run. The files themselves (compiled
programs, ELFs, UART logs, receipts) were written by other tools and are referenced by sha256, never copied here.

```
artifacts/<name>/artifact.json          the manifest (schema atlas.perf.artifact)
artifacts/<name>/runs/<id>/run.json     what ran the run (below); <id> is <platform>-<YYYYMMDD>[-<n>]
```

## What a manifest holds

The name, kind (`kernel`, `layer`, `model` or `probe`), a one-line description, the workload, how it was built
(commits, command, design and ISA digests, platform), its inputs (`compiled`, `elf`, `graph`), its runs, and every
file it uses:

```json
{"path": "runs/tl100-20261201/uart.log", "bytes": 11756, "sha256": "623d0633...",
 "locations": ["out/experiments/atlas/tl100/f2-ddr-k64/merlin-k64.uartlog"]}
```

`path` is where the file sits in the store. `locations` says where it can be obtained today: a path relative to
`$MERLIN_ROOT` (default: the `merlin` checkout beside this one), an absolute path, an `https://` URL, or an `s3://`
URL (listed, never fetched automatically). The ISA tables are not a file of the artifact: programs are decoded with
the Merlin design whose digest is `build.isa_sha256` (`$MERLIN_OOT_DESIGN`, the design Merlin keeps beside each tile,
or `$MERLIN_ROOT/examples/designs/atlas/spec`; reading it needs `merlin/src` on `PYTHONPATH`).

## Where files come from

`@NAME` finds each file it needs in this order, and uses it only if its size and sha256 match the manifest:

1. the artifact store, `$ATLASCC_ARTIFACT_STORE` (default `~/.cache/atlascc/artifacts`), laid out as `<name>/<path>`;
2. its `locations`, in order: a local file is copied into the store, an `https://` URL is fetched with curl into it;
3. otherwise the command stops with what is missing, for example: `artifact k64-matmul needs
   runs/tl100-20261201/uart.log (sha256 623d06333d80...): ... set MERLIN_ROOT to the Merlin checkout that holds them,
   run atlascc perf artifacts fetch k64-matmul --from DIR, or set ATLASCC_ARTIFACT_STORE to a store that has them`.

A run folder in the store also gets a copy of its `run.json`, so it is a whole run directory.

## Commands

```bash
python -m atlascc.perf artifacts list                       # name, kind, files, how many are in the store, runs
python -m atlascc.perf artifacts show k64-matmul            # every file: size, sha256, in the store or not, location
python -m atlascc.perf artifacts fetch k64-matmul           # copy its files into the store from their locations
python -m atlascc.perf artifacts fetch k64-matmul --from DIR|URL
python -m atlascc.perf artifacts path k64-matmul compiled   # the store path, fetched if missing (for scripts)
python -m atlascc.perf artifacts check [NAME]
```

`fetch --from DIR` looks for each file at `DIR/<path>`, `DIR/<name>/<path>`, `DIR/<location>`, then anywhere below
`DIR` with the same size and sha256, so a Merlin output tree, a FireSim results directory or another store all work.
`--from URL` fetches `URL/<path>`.

`check` always validates the manifests: schema, file entries, inputs, each `run.json`, and that this folder holds
nothing else. It checks the size and sha256 of every file found in the store or at a location, and the log of every
run whose files are found (it must pass `atlascc perf log` with a `STATUS 0` window). Files found nowhere are
reported as "not available here", which is not a failure.

## Adding an artifact and a run

```bash
python -m atlascc.perf artifacts add k64-matmul --kind kernel --platform tl100 \
    --from merlin/out/experiments/atlas/tl100/k64/compiled --from merlin/out/experiments/atlas/tl100/k64/kit/chip.elf \
    --describe "One 32x64x32 FP8 matmul on Atlas MXU1" --workload "matmul 32x64x32, FP8 in, BF16 out"
python -m atlascc.perf artifacts add k64-matmul --add-run --run f2-ddr-k64/merlin-k64.uartlog \
    --results s3://bucket/firesim-runs/TS/
```

`add` writes the manifest: each file's size, sha256 and where it is now as its location. It copies nothing into the
repository; `--store` also copies the files into the store. `--from` takes a compiled deployment directory (with
`application/deployment.json`), a tile `compiled/` directory, a `program.bin`, an ELF, a graph or any file; repeat
it. `--run` takes a UART log, a run receipt, npu_model statistics or the directory FireSim writes for a job
(`uartlog`, `HW_CFG_SUMMARY`); it writes `runs/<id>/run.json`. The run must pass `atlascc perf log`: its source fits
the platform and it has a `STATUS 0` window. The platform, source and date come from the log when it shows them;
otherwise pass `--platform`, `--source` and `--date`. Keep the files where the locations say (or add a location
others can reach, such as an `https://` URL), then commit the manifest and `run.json`.

## run.json

| Field | Required | Value |
| --- | --- | --- |
| `schema` | yes | `atlas.perf.run` |
| `platform` | yes | a `src/atlascc/perf/platforms/*.json` id: `tl100`, `tl100-rtl`, `board`, `npu-model` |
| `source` | yes | `firesim-fpga`, `firesim-metasim`, `rtl-sim`, `board` or `npu-model` |
| `date` | yes | `YYYY-MM-DD`; the run id is `<platform>-<YYYYMMDD>[-<n>]` |
| `exit_status` | yes | the guest status of the `STATUS` line, or null |
| `results` | yes | where the full results live (an `s3://` path or a directory), or null |
| `simulator` | rtl-sim | `vcs`, `verilator` or `xcelium` (also allowed for firesim-metasim) |
| `bitstream` | firesim-fpga | the AGFI; it must be the platform's `bitstream.agfi` |
| `hw_config` | no | the FireSim hardware config |
| `board` | no | the board id, for board runs |
| `clock_hz` | no | the core clock, only when it is not the platform default |
| `elf_sha256` | no | the ELF that ran; `check` compares it with the artifact's ELF |
| `notes` | no | anything else worth knowing about the run |

`check` refuses other fields.

## Using an artifact

`@NAME` stands for the artifact's input of the kind a command wants: its compiled program for `compiled` and
`intensity --deployment`, its latest run for `--measure` and `log`, both for `utilization` and `roofline`. `@NAME/runs/<id>` names one run.

```bash
python -m atlascc.perf compiled @k64-matmul --measure @k64-matmul   # predicted vs measured PMU counters
python -m atlascc.perf utilization @tinyllama-tl100-tiles            # its compiled program and its run
python -m atlascc.perf log @tinyllama-tl100-tiles/runs/tl100-20261202
```
