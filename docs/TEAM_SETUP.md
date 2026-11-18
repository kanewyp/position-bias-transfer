# Team setup

Each teammate runs compute in their **own GCP project** and uses their own $100 education credit. The shared bucket is `gs://fme-team-bucket`, owned by the hub project `foundationmodelengineeringcu`. Teammates get bucket access only; they do not need access to the hub project.

In commands below, `<YOUR_PROJECT_ID>` means the GCP project ID you created for yourself. Do not use `foundationmodelengineeringcu` for your VM project.

## 1. Laptop

1. Install Git, [uv](https://docs.astral.sh/uv/getting-started/installation/), the
   [gcloud CLI](https://cloud.google.com/sdk/docs/install), and VS Code with Remote-SSH
   (Windows: use WSL).
2. Accept the GitHub invite, then verify `ssh -T git@github.com` greets you.
3. Clone the repo and run the offline checks:

   ```bash
   git clone git@github.com:kanewyp/position-bias-transfer.git
   cd position-bias-transfer
   cp .env.example .env
   make setup
   make demo
   make test
   ```

   The example `.env` already points to `gs://fme-team-bucket`. Keep `.env` private; never commit it.

## 2. Create and configure your GCP project

Use a **paid billing account**; Free Trial billing accounts cannot use GPUs. Replace the value below with your own GCP project ID and use it in the commands that follow:

```bash
YOUR_PROJECT_ID="your-unique-project-id"
gcloud auth login
gcloud projects create "$YOUR_PROJECT_ID"
gcloud config set project "$YOUR_PROJECT_ID"
gcloud billing projects link "$YOUR_PROJECT_ID" --billing-account="YOUR_BILLING_ACCOUNT_ID"
gcloud services enable compute.googleapis.com storage.googleapis.com
```

Request quota in **IAM & Admin → Quotas** for `GPUs (all regions)` and `NVIDIA L4 GPUs` in `us-central1` (at least 1 each). Request preemptible L4 quota only if you plan to use spot VMs.

Set a $100 budget with alerts at 50%, 90%, and 100%.

## 3. Set up networking before creating a VM

Columbia’s organization policy blocks public VM IPs. The VM uses Cloud NAT for outbound internet and IAP for SSH; do not request a public IP.

With your own project selected in gcloud, run:

```bash
bash scripts/gcp/setup_network.sh
```

**Cost warning:** Cloud NAT costs about **$1/day per project** while it exists, even when your VM is stopped. On a long break, remove it with:

```bash
bash scripts/gcp/setup_network.sh --delete
```

Run the setup command again before creating another no-public-IP VM.

## 4. Request access to the shared bucket

Send Kane your Google account email and your project’s default VM service account:

```bash
PROJECT_NUMBER="$(gcloud projects describe "$YOUR_PROJECT_ID" --format='value(projectNumber)')"
echo "${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
```

Kane (or the bucket owner) grants access from the hub project:

```bash
gcloud config set project foundationmodelengineeringcu
bash scripts/gcp/bucket_setup.sh fme-team-bucket foundationmodelengineeringcu \
  user:YOUR_GOOGLE_EMAIL \
  serviceAccount:YOUR_VM_SERVICE_ACCOUNT
```

Replace the two `YOUR_...` values with the email and service account you sent. This grants access to the bucket; it does not grant access to the hub project. After access is granted, restore your own active project with `gcloud config set project "$YOUR_PROJECT_ID"`.

## 5. Create and connect to your GPU VM

Choose a unique VM name, distinct from your project ID. For example:

```bash
VM_NAME="posbias-yourinitials-l4"
gcloud config set project "$YOUR_PROJECT_ID"
bash scripts/gcp/create_vm.sh "$VM_NAME"
```

The script tries zones in `us-central1` and prints the zone in which the VM was created. It creates a `g2-standard-4` with one L4 and no public IP.

**All three zones failed with `ZONE_RESOURCE_POOL_EXHAUSTED`?** This means GCP has no free L4
capacity anywhere in `us-central1` right now, for any customer — it is not quota and not
another teammate's VM (everyone has their own project). There is no automatic queue for a
plain `create_vm.sh` run, so either retry later, or add `--flex` to queue the request and
auto-create the VM once capacity frees up (uses Dynamic Workload Scheduler's Flex Start mode;
see the comment header in `scripts/gcp/create_vm.sh` for how to tune the wait/run duration):

```bash
bash scripts/gcp/create_vm.sh "$VM_NAME" g2-standard-4 100 --flex
```

Use the printed zone in this IAP SSH command:

```bash
gcloud compute ssh "$VM_NAME" \
  --project="$YOUR_PROJECT_ID" \
  --zone="YOUR_VM_ZONE" \
  --tunnel-through-iap -- -A
```

Replace `YOUR_VM_ZONE` with the zone printed by the script. `-A` forwards your SSH agent so the VM can clone the private GitHub repository.

On the VM:

```bash
git clone git@github.com:kanewyp/position-bias-transfer.git
cd position-bias-transfer
cp .env.example .env
bash scripts/gcp/vm_bootstrap.sh
```

The bootstrap installs the project’s GPU dependencies, checks CUDA and bucket access, and runs the offline demo. If bucket access is not ready yet, ask Kane to grant it and rerun the bucket check.

For VS Code Remote-SSH, run `gcloud compute config-ssh` on your laptop, then add `ForwardAgent yes` to the generated host entry before connecting.

## 6. Stop resources when finished

Stop your VM when you are done; its boot disk can still incur charges while stopped:

```bash
gcloud compute instances stop "YOUR_VM_NAME" \
  --project="YOUR_PROJECT_ID" \
  --zone="YOUR_VM_ZONE"
```

The VM also has a 60-minute idle auto-shutdown, but do not rely on it instead of stopping the VM yourself. Remember that Cloud NAT continues to cost about $1/day until deleted.

**Restarting a stopped VM is not guaranteed either.** Per Google's own docs: "Stopping a compute
instance releases its compute resources back to the zone. You can only restart the instance if
the zone has sufficient available resources." A VM you created successfully last week can still
fail to `gcloud compute instances start` this week if that zone is stocked out again — the same
`ZONE_RESOURCE_POOL_EXHAUSTED` error can resurface. If `start` fails, delete the VM and recreate
it with `create_vm.sh` (retrying zones, `--spot`, or `--flex`) rather than waiting on one zone.

## 7. Realistic expectations for weekly experiments

- **No step here guarantees a VM.** `--flex` and `--spot` both reduce, but do not eliminate, the
  chance of a capacity failure — budget time each week for the possibility of a retry or an
  all-zones failure, especially during peak weekday hours.
- **Budget math (check current prices before relying on these):** as of this writing,
  `g2-standard-4` + 1x L4 is about **$0.71/hr on-demand**, **~$0.56/hr with `--flex`**, and
  **~$0.42/hr with `--spot`** in `us-central1` ([accelerator-optimized pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized)).
  Across a semester, **Cloud NAT's ~$1/day adds up fast** (~$30/month) if left running
  continuously — this alone can consume a large share of a $100 credit. Delete it
  (`bash scripts/gcp/setup_network.sh --delete`) between weekly sessions or long breaks, and
  re-run `setup_network.sh` before the next VM.
- **Prefer fewer, longer VM sessions over many short-lived ones.** Every new `create_vm.sh` run
  (and every VM restart) re-enters the capacity lottery; batching a week's experiments into one
  sitting reduces how often you're exposed to a stock-out.
- **Track spend weekly** in the GCP Billing console against your budget alerts (set up in step 2)
  so a bad week doesn't quietly burn through the $100 credit before results are in.