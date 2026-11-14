# Team setup (~30 min)

## 1. Laptop
1. Install git, [uv](https://docs.astral.sh/uv/getting-started/installation/),
   [gcloud CLI](https://cloud.google.com/sdk/docs/install), VS Code + Remote-SSH (Windows: WSL).
2. Accept the GitHub invite (expires after 7 days); `ssh -T git@github.com` must greet you.
3. ```bash
   git clone git@github.com:kanewyp/position-bias-transfer.git && cd position-bias-transfer
   cp .env.example .env && make setup && make demo && make test
```

## 2. Google Cloud (today - GPU quota is the slow step)
1. Credits on a **paid** billing account (Free Trial cannot use GPUs).
2. ```bash
   gcloud auth login
   gcloud projects create posbias-<you> && gcloud config set project posbias-<you>
   gcloud billing projects link posbias-<you> --billing-account=<ID>   # gcloud billing accounts list
   gcloud services enable compute.googleapis.com storage.googleapis.com
```
3. Console -> IAM & Admin -> Quotas: `GPUs (all regions)` = 1, `NVIDIA L4 GPUs` (us-central1) = 1
   (+ `Preemptible NVIDIA L4 GPUs` = 1 for spot).
4. Billing -> Budgets & alerts: $100, alerts at 50/90/100%.
5. Send Kane your Google email and VM service account:
   `echo "$(gcloud projects describe "$(gcloud config get-value project)" --format='value(projectNumber)')-compute@developer.gserviceaccount.com"`
   (Kane runs `bash scripts/gcp/bucket_setup.sh posbias-team-kanewyp posbias-kanewyp user:<email> serviceAccount:<sa>`.)

## 3. GPU VM (after quota approval)
```bash
bash scripts/gcp/create_vm.sh posbias-<you>             # 1x L4, g2-standard-4 (~$0.71/h)
gcloud compute ssh posbias-<you> --zone <zone> -- -A    # -A forwards your GitHub key
git clone git@github.com:kanewyp/position-bias-transfer.git && cd position-bias-transfer
bash scripts/gcp/vm_bootstrap.sh
```
VS Code: `gcloud compute config-ssh`, add `ForwardAgent yes` for the host, connect via Remote-SSH.
If the 7B teacher runs out of CPU RAM while loading, recreate that one VM with
`bash scripts/gcp/create_vm.sh posbias-teacher g2-standard-8` (32 GB RAM, ~$0.85/h).
**Stop the VM when done:** `gcloud compute instances stop posbias-<you> --zone <zone>`
(auto-stops after 60 idle minutes with no SSH connection).
