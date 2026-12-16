# Publishing this repository

## Option A: browser upload (no git needed)

The package `ATMOS_do_wgrania_na_GitHub.zip` contains two folders, `czesc_1_wgraj_najpierw` and `czesc_2_wgraj_potem`, because the GitHub web upload accepts fewer than 100 files at a time. Together they hold the whole repository.

1. github.com -> **New repository**, name `ATMOS`, Public, **without** README, .gitignore or licence -> **Create repository**.
2. Click **uploading an existing file**.
3. Open `czesc_1_wgraj_najpierw`, select **everything inside** (Ctrl+A), drag it into the browser window, wait until the list is complete, then **Commit changes** (to `main`).
4. On the repository page: **Add file -> Upload files**, do the same with `czesc_2_wgraj_potem`.
5. Check the **Actions** tab: the `ci` workflow runs on every push (the `verify-sources` job may be red if the official Zenodo file does not parse; it does not block anything, open its log).

Drag the *contents* of each folder, not the folder itself, otherwise the paths get an extra level.

## Option B: with git (branches and pull requests)

`ATMOS_complete.zip` (from the earlier hand-over) contains the same files with a git history: one feature branch per step merged with `--no-ff`, and the branch `docs/readme-and-specs` left unmerged for a real pull request. Merges done locally are not pull requests; a PR exists only on GitHub. To use it:

```bash
git config user.name "Your Name" && git config user.email "you@example.com"
git rebase --root --rebase-merges --exec 'git commit --amend --no-edit --reset-author'   # optional: your name on all commits
git remote add origin https://github.com/<your-login>/ATMOS.git
git push -u origin --all
```

Then open a pull request `docs/readme-and-specs` -> `main` on GitHub and merge it.

## Rules for further work

One branch per change, small commits (`type(scope): what and why`), a pull request for every merge, CI green before merging.
