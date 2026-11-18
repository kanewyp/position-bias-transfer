# Privacy and artifact review before pushing

Run this checklist before every push and PR, including changes in `experiments/`.
GitHub access is not a reason to commit secrets or private information. This is a
review aid, not a guarantee that every leak will be detected.

## What stays out of Git

- **Credentials:** real `.env` files, API keys, Hugging Face tokens, passwords,
  OAuth tokens, SSH private keys, GCP service-account key JSON files, application
  default credentials, and signed URLs. Never create or commit service-account keys
  just to access the bucket.
- **Personal and private information:** teammates' email addresses, service-account
  identities, private project or billing details, student information, private
  conversations, and screenshots containing them. Use placeholders in examples.
- **Experiment artifacts:** datasets and samples copied from them, raw prompts and
  model responses, teacher labels/logits, model weights, adapters, checkpoints,
  local caches, and everything under `data/` and `runs/`. Use the shared bucket
  for project data and run artifacts, with agreed ownership and access controls.
- **Hidden output:** notebook cell outputs, logs, debug dumps, screenshots, and
  generated reports can contain any of the above. Clear or sanitize them before
  committing. Small figures and tables in `reports/` may be committed only after
  checking they contain aggregate results, no secrets or personal data, and no
  raw dataset or model output.

The committed `.env.example` contains placeholders, not actual credentials. Keep it
that way. The repository's `.gitignore` covers `.env`, root `data/` and `runs/`, and
some artifact extensions; **it does not cover every `.env.*` file, key, notebook
output, secret, or sensitive report**. Ignored files already tracked by Git remain
tracked. Never use `git add -f` to bypass ignore rules for protected files.

## Local checks

From the repository root, update the local base reference and inspect the files
that would be shared. This does not switch branches or change your working files:

```bash
git fetch origin main
git status --short
git diff --name-status origin/main...HEAD
git diff --name-status
git diff --cached --name-status
git ls-files --others --exclude-standard
```

Inspect the branch changes, unstaged changes, staged changes, and relevant untracked
files locally. For example:

```bash
git diff origin/main...HEAD
git diff
git diff --cached
```

These commands can display sensitive content locally. **Do not paste their raw output
into chat, issues, PRs, or external tools.** Inspect notebooks, generated documents,
and binary files separately; a text diff may not expose their contents. Review any
earlier commits included in the branch as well: removing a secret in a later commit
does not erase it from history.

Check the tracked paths that must be absent and the ignore rules:

```bash
git ls-files -- .env 'data/**' 'runs/**' '*.parquet' '*.safetensors' '*.pt' '*.bin'
git check-ignore -v .env data/pairs_v1.parquet runs/
git diff --check
```

The first command should print no paths. It is not a complete secret scan: check
other credential files, extensions, notebook outputs, and history separately.
`.env.example` is an intentional tracked template and must contain placeholders only.

## Ask Copilot for a review

After local inspection, ask Copilot to read this file and review your current branch.
Use your approved repository environment; do not copy credentials or raw sensitive
content into the prompt:

> Review my branch against `docs/PRIVACY_REVIEW.md` before I push. Compare the
> branch with `origin/main`, and inspect staged, unstaged, and relevant untracked
> files, including notebooks and generated reports. Check earlier branch commits
> as well as the final diff. Report only file paths, line numbers where applicable,
> categories, and remediation; never reproduce secret values or personal details.
> State what you could not inspect, and do not modify or push anything.

Resolve each finding and review again. Copilot is a second set of eyes, not a
substitute for your own review or a dedicated secret scanner. If your environment
already provides an approved secret scanner, run it locally too; follow its safe
handling guidance and do not publish its raw output.

## If something sensitive was committed

**Stop: do not push.** Remove it from the proposed changes and ask the repository
owner for help cleaning any affected commit history before sharing the branch.
Do not rewrite shared history without coordination. If a credential was pushed or
otherwise exposed, treat it as compromised: promptly revoke or rotate it, notify
the owner through a private channel, and coordinate cleanup. Deleting a file in a
new commit alone does not remove it from Git history.
