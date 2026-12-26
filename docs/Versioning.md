# Versioning and Changelog

## Overview

This project uses two files to track releases:

| File | Purpose |
|------|---------|
| `VERSION` | Single source of truth for the current version (read by CMake) |
| `CHANGELOG.md` | Human-readable history of notable changes per release |

## VERSION file

Contains a single line like `0.2.0-dev`.

- The `-dev` suffix indicates unreleased development work on `main` (the release workflow removes it before tagging).
- CMake reads this file at configure time and strips the suffix to set `project(neuriplo-tasks VERSION X.Y.Z)`.
- Follows [Semantic Versioning](https://semver.org/): `MAJOR.MINOR.PATCH`.

## CHANGELOG.md

Follows the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) format.

Sections per release:
- **Added** — new features
- **Changed** — changes to existing functionality
- **Fixed** — bug fixes
- **Removed** — removed features
- **Deprecated** — features marked for future removal

Unreleased work goes under the `[Unreleased]` heading at the top.

## Day-to-day workflow

When merging a PR into `main`, add a line under `[Unreleased]` in the appropriate section. Example:

```markdown
## [Unreleased]

### Added
- Support for new model type `yolo26seg`
```

## Release workflow

Releases are cut from a verified commit on `main` (trunk-based, platform
ADR 0016). Use a short-lived branch from `main` for the release metadata PR;
an optional `release/vX.Y` branch is only for a targeted historical patch and is
deleted after its tag and GitHub Release exist.

1. **Start from current `main`**:
   ```
   git checkout main
   git pull --ff-only origin main
   git checkout -b chore/release-0.2.0
   ```

2. **Update VERSION** — remove the `-dev` suffix:
   ```
   0.2.0
   ```

3. **Update CHANGELOG.md** — rename `[Unreleased]` to the new version with today's date, and add a fresh empty `[Unreleased]` section:
   ```markdown
   ## [Unreleased]

   ## [0.2.0] - 2026-04-15

   ### Added
   - ...
   ```
   Update the comparison links at the bottom:
   ```markdown
   [Unreleased]: https://github.com/neuriplo/neuriplo-tasks/compare/v0.2.0...HEAD
   [0.2.0]: https://github.com/neuriplo/neuriplo-tasks/compare/v0.1.0...v0.2.0
   ```

4. **Merge the release PR into `main`** and tag the verified commit:
   ```
   git checkout main
   git pull --ff-only origin main
   git tag -a v0.2.0 -m "Release v0.2.0"
   git push origin v0.2.0
   ```

5. **Create the GitHub Release** for the tag — **mandatory, never skip**:
   Extract the release section from `CHANGELOG.md` (everything under
   `## [X.Y.Z]` down to the next `## [` header) and pass it via `--notes`:
   ```
   gh release create v0.2.0 --repo neuriplo/neuriplo-tasks --title "v0.2.0" \
     --latest \
     --notes "$(sed -n '/^## \[0\.2\.0\]/,/^## \[/{ /^## \[/!p}' CHANGELOG.md | sed '/^$/N;/^\n$/d')"
   ```

   Never use `--generate-notes` — it produces commit-based notes that bypass
   the curated `CHANGELOG.md`. The changelog is the single source of truth.

   Always pass `--latest` when releasing the newest version. GitHub picks the
   "Latest" badge by each release's **publish timestamp**, not by semver order,
   so without an explicit pin any release published afterwards — including an
   old version backfilled later — steals the badge.

   Verify the badge landed on the right tag:
   ```
   gh api repos/neuriplo/neuriplo-tasks/releases/latest --jq .tag_name
   ```

   Every tag must have a corresponding release. There must never be a tag
   visible on GitHub without a matching release entry. If you discover a
   missing release (tag exists, release does not), create it immediately —
   following the backfill rules below.

### Backfilling missing releases

When creating releases for tags that already exist, two rules prevent the
"Latest" badge from ending up on an old version:

1. Iterate **oldest → newest** (`git tag --sort=v:refname`), never newest-first.
2. Pass `--latest=false` on every release older than the current version, and
   `--latest` only on the highest one.

```
for tag in $(git tag --sort=v:refname); do
  gh release view "$tag" >/dev/null 2>&1 && continue
  gh release create "$tag" --repo neuriplo/neuriplo-tasks --title "$tag" \
    --latest=false \
    --notes "$(sed -n "/^## \[${tag#v}\]/,/^## \[/{ /^## \[/!p}" CHANGELOG.md | sed '/^$/N;/^\n$/d')"
done
gh release edit "$(git tag --sort=-v:refname | head -1)" --latest
```

The final `gh release edit ... --latest` re-pins the badge to the highest tag
regardless of publish order. Confirm with the `releases/latest` check above.

6. **Bump the next development version on `main`** — open a follow-up PR that
   sets `VERSION` to `0.3.0-dev` and adds a fresh `[Unreleased]` section if
   needed.
