# DevLog-000: Limits and plan

| | |
|---|---|
| Started | 2026-12-24 22:20 PST |
| Status | finished 2026-12-24 23:43 PST |

## Hard limits
1. Work until midnight, 2026-12-25 00:00 PST. Own schedule: freeze and final commit before 23:52.
2. Work only in new folders of this repository. Everything else is read-only.
3. The work is to be published: no private information or private projects, no names, private paths, e-mail, tokens, employers.
4. At most 10 parallel workers, counted before each start, and light use of the shared computer: one light process each, no GPU jobs, at most three test browsers at once, no new dependencies.
5. Keep notes, so that these limits stay in view.
6. The usual conventions of the repository: no emoji; no invented numbers, quotes or citations; check before saying done; dark UI, sharp corners, short visible text with the rest behind an "i"; ISO dates; no internal codes in the UI; local commit of this folder only, no push.
7. Never open windows on the desktop; do not touch processes, servers or browser profiles not started here. Preview port 48650.

## Idea
Run It Again: landmark experiments with light, each a working instrument. The visitor operates the apparatus, takes the data, gets a number, and only then sees what was published. The past result is never presented as better or worse than it was.

## Method for each experiment
1. Source dossier from primary sources: `sources/<slug>.md`.
2. Physics as pure functions with unit tests: `web/x/<slug>.physics.js`, `tests/<slug>.test.mjs`.
3. Instrument: `web/x/<slug>.js`, facts in `web/x/<slug>.json`.
4. Review by an agent that did not build it: physics, history, use, looks.

## Checklist
- [x] Shared page and controls, one worked example
- [x] Dossiers
- [x] Experiments
- [x] Reviews
- [x] Index with timeline, README, final check, commit

## Notes on limits
- 22:55 roles kept strictly apart from here on: builders build, reviewers review, the coordinator only checks and integrates.
- 22:55 for under a minute 11 agents ran, one over the limit of 10, because a builder was resumed without counting first. Stopped at once. Rule: count with the agent list before every launch or resume.
- 23:15 no new experiment starts; 23:20 and 23:34 two further short rounds with their own deadlines (DevLog-015). At most 10 agents ran at a time after the two slips.
