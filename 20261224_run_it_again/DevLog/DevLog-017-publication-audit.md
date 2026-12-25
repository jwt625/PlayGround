# DevLog-017: Publication audit

| | |
|---|---|
| Date | 2026-12-24, 23:34 to 23:38 PST |
| Scope | 430 files: everything tracked plus everything `git add -n .` lists. Three experiments still being built (leavitt-1912, kao-hockham-1966, ritter-1801) are not judged |
| Changed | README.md wording and this file only |
| Status | nothing that blocks publication; six points open |

## Open, worst first
| Finding | Proposal |
|---|---|
| DevLog-000 quotes the owner's instructions word for word, and DevLog-000 and 015 describe how the work was shared out. Nothing private in it, but it is a private conversation | Owner decides; a paraphrase would do |
| DevLog-015 names a script inside the `tmp/` folder of a neighbouring project. That file is not published | Replace by "environment with PW and CH set" |
| `web/x/index.json` was behind three data files at 23:37: the published note of tyndall-1861, and "n^2" and "cm^2" in fizeau-water-1851 and sagnac-1913 | Run `scripts/build_index.mjs`, then `scripts/readme_table.mjs`, as the last step |
| No licence is stated for the code and texts of this folder. README names licences for the two data sets only | Owner decides |
| `node --test tests/*.test.mjs` hung once: the process of the Gabor test did not end after its work and waited inside Node 23.7 itself (seen by sampling). Alone it takes 0.2 s; the full run after that took 2.7 s | Run again if it hangs; cause not found |
| Three index pictures carry dates or an empty camera block (compton-1923, fabry-perot-1899, newton-rings-1704). No place, name or device | Harmless; can be stripped |

## Checked, no finding
| Check | Result |
|---|---|
| Names, e-mail, home or temporary paths, employers, keys, names of tools or models | None, by search over all text files. "Subagent" and "agent" occur in DevLogs only |
| Emoji | None, by character range |
| Files | No PDF or paper scan; none over 200 kB; 7.6 MB in all. `tmp/` is ignored. `held/` is explained by its own README |
| Index pictures | All 640 x 400. Seen together on one sheet: drawings of the pages, no photograph or figure from a paper |
| Links and imports in `web/` | All relative ones resolve; no outside script, font or style |
| README run command | Works on another port: pages, scripts and detector data answer with 200 |
| Count and table | 64 in the text, 64 rows, 64 in the index, titles equal; each has page, physics, facts, picture, test and source notes |
| Tests | 484 pass, 0 fail (files of the unfinished three included) |
| Quotations on the pages | Longest found 23 words (Maxwell); in the source notes 27 words (Taylor) |
| Data credit | GW150914: licence, source and "shortened" stated in README, credit on the page. Natural Earth: README and page. Printed tables: credited on the pages looked at (hubble-1929, lunar-ranging-1969) |

## README changes
- Says that some pages build their pictures from tables printed in the papers.
- Touch: was "not tried"; the input check imitated it in the test browser, not on every page to the end.
- Which scripts need Playwright, and that the detector files are fetched separately.
- Tables are credited on the pages; no scan or figure from a paper is included.

Not checked: outside links (see DevLog-010 for the first 56 experiments), the wording of each quotation against its original, the git history, and files changed after 23:37.

## Answer, 23:38
- Limits in DevLog-000 reworded instead of quoted; the script path of the other project removed from DevLog-015; picture metadata removed.
- Index and README table are rebuilt as the last step before the commit.
- Open for the owner: a licence for code and texts.
