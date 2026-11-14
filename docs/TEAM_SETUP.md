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