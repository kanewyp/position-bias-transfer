# VM_RUNBOOK.md — Troubleshooting GPU VM work (and how to navigate BUILD_GUIDE while you do it)

> **For:** whoever is running teacher labeling, LoRA training, or evaluation on a GCP VM.
> **Companion:** [TEAM_SETUP.md](TEAM_SETUP.md) for first-time VM creation; [BUILD_GUIDE.md](BUILD_GUIDE.md)
> for the exact spec of whatever experiment you're implementing; [EXPERIMENT_QUICKSTART.md](EXPERIMENT_QUICKSTART.md)
> for the day-to-day git/branch workflow.
>
> **Why this doc exists:** while building and running E1, almost every real problem we hit was an
> **operational** problem (wrong machine, wrong account, a stale process, buffered output) — not a
> methodology bug in the actual Python/ML code. If something looks broken, check this doc first.
> It is organized by symptom, not by topic, so you can search for the error text you're seeing.

---

## 0. The single most common mistake: not knowing which machine you're on

Almost every confusing session starts the same way: a command is run on your **local laptop**
when it was meant for the **VM**, or vice versa. Before debugging anything else, check:

```bash
hostname
```

If this prints your laptop's name (not something like `kw-posbias-vm`), you are **not** on the
VM. A local WSL/laptop terminal:
- has no real NVIDIA GPU driver (`nvidia-smi` will fail — that's expected, not a bug)
- should never need the `vllm` extra (`uv sync --extra dev --extra ml` only, per BUILD_GUIDE §5)
- is where you edit code and run `git`/`gcloud` account/project management commands

The VM is where `uv run python experiments/...` with real models actually happens.

**A new VS Code window opened via Remote-SSH is a different connection than your regular local
terminal**, even if both are open side by side. Check the bottom-left status bar / prompt
hostname before assuming "the terminal" is the one you think it is.

---

## 1. GCP account / project confusion

**Symptom:** `gcloud projects list` doesn't show a project you expect, or resources end up in
the wrong place.

- Run `gcloud auth list` and confirm the account with `*` is actually yours (not a leftover
  session under a different Google account).
- Run `gcloud config get-value project` before anything that creates resources. If it's wrong:
  ```bash
  gcloud config set project "$YOUR_PROJECT_ID"
  ```
- **Never create VMs or run training in `foundationmodelengineeringcu`** — that project is the
  hub project for the shared bucket only (see [TEAM_SETUP.md](TEAM_SETUP.md) §1, §4). If you
  switched to it to grant bucket access (step 4), **switch back** immediately after:
  ```bash
  gcloud config set project "$YOUR_PROJECT_ID"
  ```
  Forgetting this single step is why a VM can end up created in the wrong project.

---

## 2. VM creation / restart fails with `ZONE_RESOURCE_POOL_EXHAUSTED`

This means Google has no free L4 capacity right now — for everyone, not just you. It is not a
quota problem.

- **Creating a new VM:** use `--flex` (queues the request instead of failing instantly):
  ```bash
  bash scripts/gcp/create_vm.sh <vm-name> g2-standard-4 100 --flex
  ```
  See the comment header in `scripts/gcp/create_vm.sh` for `FLEX_WAIT`/`FLEX_RUN` tuning.
- **Restarting an existing stopped VM:** `gcloud compute instances start` has **no** flex/retry
  option, and a VM's zone is fixed at creation — you cannot "try another zone" without deleting
  and recreating it (which loses the boot disk and everything on it, since disks are zonal and
  can't attach to an instance in a different zone). If a restart keeps failing, either retry
  periodically or accept the loss and recreate fresh in a different zone.
- A simple local retry loop while you wait:
  ```bash
  while true; do
    gcloud compute instances start <vm-name> --zone=<zone> --project=<project> && break
    echo "retrying in 2 min..."; sleep 120
  done
  ```

---

## 3. SSH/IAP tunnel error `4003: failed to connect to backend` (port 22)

This almost always means one of:
1. **The VM is stopped/terminated.** Check first:
   ```bash
   gcloud compute instances describe <vm-name> --zone=<zone> --project=<project> --format="value(status)"
   ```
   If `TERMINATED`, start it (see §2 above for the no-flex-on-restart caveat).
2. The IAP firewall rule is missing (rare if you ran `scripts/gcp/setup_network.sh` in the
   correct project — re-run it to confirm/create it).

**`gcloud compute config-ssh` does not work for VMs without a public IP** (this project's VMs
are all `--no-address` per Columbia's org policy) — it silently does nothing useful. For VS Code
Remote-SSH, manually add to `~/.ssh/config` instead (the values below are printed by
`create_vm.sh` on success — use that output rather than retyping from memory):
```
Host <vm-name>
    HostName <vm-name>
    IdentityFile ~/.ssh/google_compute_engine
    User <printed-by-first-ssh-attempt>
    ProxyCommand gcloud compute start-iap-tunnel %h %p --listen-on-stdin --project=<project> --zone=<zone>
```
Run `gcloud compute ssh <vm-name> --tunnel-through-iap --project=<project> --zone=<zone> -- -A`
once first — it generates `~/.ssh/google_compute_engine` and prints the username for the `User` line.

---

## 4. `git clone` on the VM fails with `Permission denied (publickey)`

This is an SSH-agent-forwarding problem, not a GitHub access problem. Fix on your **local**
machine (agent state doesn't persist across terminal sessions/reboots):
```bash
ssh-add -l                      # if "has no identities", the agent has no key loaded
eval "$(ssh-agent -s)"           # start the agent if it's not running at all
ssh-add ~/.ssh/<your_key_file>   # whatever private key is already registered with your GitHub account
ssh-add -l                       # confirm
ssh -T git@github.com            # must show "Hi <you>!" before going anywhere near the VM
```
Then reconnect to the VM **with `-A`**:
```bash
gcloud compute ssh <vm-name> --tunnel-through-iap --project=<project> --zone=<zone> -- -A
```
On the VM, confirm forwarding actually worked before cloning:
```bash
echo $SSH_AUTH_SOCK   # must not be empty
ssh -T git@github.com # must show the same "Hi <you>!" greeting
```

---

## 5. Fresh VM is missing `uv`, `make`, or fails to compile CUDA kernels

- **`uv: command not found`** — `scripts/gcp/vm_bootstrap.sh` hasn't been run yet (or failed
  partway) on this particular clone. Run it:
  ```bash
  cd ~/position-bias-transfer   # wherever you cloned it on the VM
  cp .env.example .env
  bash scripts/gcp/vm_bootstrap.sh
  ```
- **`make: command not found`** — the Deep Learning VM image doesn't always ship a full build
  toolchain. Install it once per VM:
  ```bash
  sudo apt-get update && sudo apt-get install -y build-essential tmux
  ```
  `build-essential` also fixes JIT-compile failures from libraries like `flashinfer` (used
  internally by vLLM), which show up as:
  ```
  gcc: fatal error: cannot execute 'cc1plus': execvp: No such file or directory
  ```
  — this means `g++` wasn't actually installed, only a partial `gcc`. `apt-get install -y
  build-essential`, then clear any stale JIT cache and retry: `rm -rf ~/.cache/flashinfer`.

---

## 6. `data/pairs_v1.parquet` (or `data/teacher_v1/...`) not found

`data/` is git-ignored on purpose (never commit datasets). A fresh VM clone never has it:
```bash
mkdir -p data
gcloud storage cp --no-clobber gs://fme-team-bucket/data/pairs_v1.parquet data/pairs_v1.parquet
```
If this fails with a permission error, your VM's service account hasn't been granted bucket
access yet — see [TEAM_SETUP.md](TEAM_SETUP.md) §4.

---

## 7. vLLM `TypeError: LLM.generate() got an unexpected keyword argument ...`

**vLLM's Python API changes between versions** (this project saw a jump from the `>=0.6.3`
floor pinned in `pyproject.toml` to `0.33.0` actually installed — a huge gap). Never assume the
API you remember (or that an LLM assistant wrote against an older version) still matches.
Before trusting any vLLM-based code, check what's actually installed **on the VM**:
```bash
uv run python -c "import vllm; print(vllm.__version__)"
uv run python -c "import inspect, vllm; print(inspect.signature(vllm.LLM.generate))"
uv run python -c "import inspect, vllm; print(inspect.signature(vllm.LLM.__init__))"
```
Concretely: newer vLLM dropped the `prompt_token_ids=` keyword on `generate()` in favor of
passing token-id lists directly as `prompts=`. If `VLLMJudge` in `src/posbias/judge.py` ever
breaks on a vLLM upgrade, this is the first thing to check and re-verify against the installed
version's actual signature — don't guess from old examples or documentation.

---

## 8. Training OOMs (`CUDACachingAllocator ... memory allocation failed with OOM`)

Three independent causes, usually stacked together:

1. **Leftover stopped/zombie processes still holding GPU memory** from a previous interrupted
   run. `ps aux | grep python` and look for anything in `T`/`Tl` state (stopped, not
   running) tied to `03_train.py` or `gcloud storage rsync` — these still reserve GPU memory
   until actually killed:
   ```bash
   kill -9 <pid> <pid> ...          # kill every stopped training/eval process by PID
   nvidia-smi                        # confirm memory usage actually drops back down
   ```
   `<defunct>` zombies are harmless and don't need killing (they're already dead, just waiting
   for their parent to reap them).
2. **Gradient checkpointing silently not saving memory with PEFT.** You must pass
   `use_reentrant=False` explicitly:
   ```python
   model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
   ```
   Without this, checkpointing can fail to reduce memory as expected when combined with a
   frozen base model + LoRA adapters.
3. **Micro-batch size too large for the longest sequences in the data.** Lower it:
   pass `micro_batch=` to `posbias.train.train(...)` (or `1` if still OOMing). With
   `GRAD_SCALING = "mean"` the gradient does not depend on micro_batch, but keep 2 to match E1
   (see `docs/decisions.md`, 2026-11-21). Do not use `experiments/kw-e1/03_train.py`: its committed
   version does not compile and its resume path is broken.

**Do not "fix" OOM by silently skipping a batch.** This is a rigor requirement, not a style
preference: BUILD_GUIDE §10.4 requires every condition/seed to train on the exact same N pairs
with the exact same effective batch — silently dropping an example on transient memory pressure
would make conditions subtly non-comparable. Instead, on OOM, recursively split the offending
micro-batch into smaller pieces and backward each piece with a correctly scaled weight so the
total gradient contribution is mathematically identical to processing it as one batch (see
`backward_with_oom_retry` in `src/posbias/train.py`).
Only raise an error (don't continue) if even a single example OOMs — that means the VM
genuinely doesn't have enough memory for this data, not that retry logic can help.

Also worth setting once per VM session, to reduce OOM from memory fragmentation specifically:
```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

---

## 9. Training "looks frozen" — no output for a long time

This is very likely **not actually stuck**. Two things compound to create this illusion:

1. Piping a Python script's output through `tee` (as `experiments/kw-e1/run_all.sh` does, to
   save logs) switches Python's stdout from line-buffered to block-buffered. `print()` calls can
   sit in a buffer for a very long time — sometimes the entire run — and only flush when the
   buffer fills or the **process exits**. A training run finishing and printing ~10 short lines
   total will likely never naturally fill an 8KB buffer, so **you may see nothing on screen
   until the whole script exits**, even though it's running correctly the entire time.
2. Progress is only printed every 50 steps in `03_train.py`, so even without buffering, a fresh
   run (not resuming from a checkpoint) can look quiet for a while just reaching step 50.

**Check real progress without relying on buffered stdout:**
```bash
nvidia-smi                                   # GPU-Util should be high (not 0%) if it's really running
tail -5 runs/e1/<condition>__s<seed>/train_log.jsonl   # flushed every step, independent of stdout buffering
stat runs/e1/<condition>__s<seed>/train_log.jsonl      # check the Modify timestamp is recent
```
If `GPU-Util` is near 0% **and** `train_log.jsonl`'s last line is stale, then it's actually stuck
and worth investigating further (check for a hung process, or an exception that didn't surface).

Permanent fix for future scripts: run Python unbuffered so prints show up immediately even when
piped — add `-u`: `uv run python -u experiments/kw-e1/03_train.py ...`.

---

## 10. Long-running jobs and your SSH connection

- **Always run anything that takes more than a few minutes inside `tmux`**, not directly in your
  SSH session:
  ```bash
  tmux new -s <name>
  <your long command>
  # Ctrl+b then d to detach — it keeps running on the VM
  ```
  Reconnect later with `tmux attach -t <name>`.
- If your SSH connection drops (`client_loop: send disconnect: Broken pipe`, laptop sleeps, wifi
  drops), **this is just the local connection dying, not the VM or your job** — as long as the
  job is inside tmux. Reconnect and `tmux attach`; do not re-run anything.
- The VM's 60-minute idle auto-shutdown only triggers when GPU utilization is **also** near 0%
  at the same time as no SSH connection — an actively-training GPU keeps the VM alive even with
  no one connected.
- **A `--flex`-created VM has a hard `max-run-duration` ceiling (default 1 day in
  `create_vm.sh`) that cannot be extended after creation** and force-terminates the VM regardless
  of what's running. Check how much time is left:
  ```bash
  gcloud compute instances describe <vm-name> --zone=<zone> --project=<project> \
    --format="value(creationTimestamp,scheduling.maxRunDuration)"
  ```
  Plan multi-hour pipelines (like training all of E1/E2/E3's conditions) around this, and push
  progress to the bucket periodically (`make push-runs`) so a forced termination doesn't lose
  unsynced work.

---

## 11. How to navigate BUILD_GUIDE.md / PROJECT_GUIDE.md / decisions.md while implementing a new experiment

- **Both guides share section numbers (§0–§16).** [PROJECT_GUIDE.md](PROJECT_GUIDE.md) explains
  *why*; the same section number in [BUILD_GUIDE.md](BUILD_GUIDE.md) has the *exact, implementable
  rule*. Read the Guide section first for context if the rule alone is confusing, then implement
  against the Spec section's precise formulas/column names.
- **[decisions.md](decisions.md) is the live source of truth for anything the abstract left open**
  (learning rate, N/steps/batch, split ratios, etc.) — check it before hardcoding a number that
  "seems reasonable"; if it's not there, it's still an open question, not a free choice.
- **Never re-derive something that already has a tested implementation.** Before writing new
  code, grep `src/posbias/` for anything that already does what you need — content/slot
  conversion, metrics, and the judge output contract must only ever exist once (`core.py`,
  `metrics.py`, `judge.py`). E2/E3 should build tables with `posbias.conditions`
  and train with `posbias.train` (GRAD_SCALING "mean", micro_batch 2), not reimplement the loop.
- **When prompting a coding agent (Claude Code or similar) to implement a new experiment slice,**
  explicitly point it at the relevant section numbers and tell it what to reuse, e.g.:
  > "Implement E2's corruption builder per BUILD_GUIDE.md §9.4. Reuse `VLLMJudge` from
  > `src/posbias/judge.py` and the trainer in `src/posbias/train.py` — don't
  > rewrite the trainer. q=0 must read `runs/e1/gold__s*` directly, not retrain it. Check
  > `decisions.md` for any frozen defaults before picking your own numbers."
  Agents (including this one, across this whole session) **will guess plausible-looking
  defaults instead of reading the spec** unless told exactly which file and section to check —
  always ask for the exact section number, not just "implement E2."
- **Verify before trusting, every time.** Throughout E1's build, every non-trivial piece (the
  frozen data, `VLLMJudge`, the training loop, the paired-bootstrap statistics) was verified by
  actually running it against real or synthetic data with known expected results — not just
  read for plausibility. Do the same for E2/E3: a tiny synthetic test that checks the known
  invariants (e.g., E2's "q=0 must exactly equal Gold", "directional and noise must treat the
  identical pairs") catches real bugs before they consume GPU-hours.
