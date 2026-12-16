# How AI was used in this project

This project was built with an AI assistant (Claude, Anthropic) in one long chat session that had a code-execution sandbox. This document records what was asked, what the AI produced, how the results were checked, what went wrong, and which privacy rules were followed. It is written to be factual: where something was **not** verified, it says so.

## 1. Prompts used

| # | Prompt | Notes |
|---|---|---|
| 1 | The full project brief (verbatim in [`prompts/01_project_brief.md`](prompts/01_project_brief.md)) | Role, rules ("never invent numbers", "phases, then stop"), deliverables A-J, dataset instructions. |
| 2 | "1. windows 11, 2. najnowsza wersja pythona 3. nie 4. ATMOS" (answers to the AI's four setup questions: operating system, Python version, Zenodo download possible = no, repository name) | In Polish: Windows 11, "the newest Python", cannot download from Zenodo, repository name ATMOS. |
| 3 | "Continue" (several times) | The assistant works in long tool-using turns; "Continue" lets it carry on. |
| 4 | "Zrób wszystko sam" ("do everything yourself") | After phase 1 the owner asked the AI to carry out all remaining phases without waiting for pasted output. This changes the working mode of the brief (which asked for one phase at a time), so **the owner must read and understand the code before explaining it in an interview** (see the checklist in section 6). |

## 2. What the AI produced

Almost everything in the repository: the SQL schema, views and data-quality checks; all Python modules in `src/atmcast`; the tests; the generated reports, charts, Excel workbook and PowerPoint deck; the Makefile, CI workflows and documentation; the specifications for Power BI and Power Automate. The AI also executed the pipeline in its sandbox, so all reported numbers come from code that actually ran (a single module, `facts.py`, feeds the reports, so no number is typed by hand).

## 3. How the results were verified

- **Automated tests** (`make test`; the count is recorded in `results_summary.md`): leakage tests (changing future values changes neither features, imputation, forecasts nor the tuning result), metric tests against hand computations, SQL tests with injected problems, validation-design tests, report-builder tests.
- **Reproduced numbers:** the Excel formulas were recalculated with LibreOffice and compared with pandas (overall WAPE, three ATMs, three weekdays); the reconciliation block in the workbook shows a difference of zero. Result tables are produced by code, and `results_summary.md` is generated from them.
- **Manual review by the AI** of generated charts (viewed as images) and of generated documents, looking for statements that contradict the numbers; several were found (section 4).
- **External facts checked against sources:** the Zenodo record pages (file name, md5, description of the imputation in the "without missing values" version), PyPI metadata (Windows wheels for Python 3.12-3.15 for every pinned package), GitHub tags for the action versions, and an independent list of England bank holidays against the `holidays` package.
- **Not verified:** the Windows commands in the README; the GitHub Actions workflows beyond YAML syntax (they were never run on GitHub); the Power BI and Power Automate specifications (not built); whether the TSPred copy of the data is identical to the Monash/Zenodo file (the `compare-sources` command exists for this and has to run where Zenodo is reachable); the code has been reviewed only by the assistant that wrote it, not by an independent person.

## 4. Problems noticed (wrong or unsupported suggestions)

1. **Wrong assumption about Python versions.** The AI first assumed that very new Python versions would lack pre-built scientific packages. A check of PyPI showed the opposite (all pinned packages have Windows wheels for 3.12-3.15). The assumption was dropped.
2. **Unreachable data source.** Zenodo could not be reached by the sandbox or by the owner. The AI did not invent data; it found the same competition data in an R package on GitHub, pinned and checksummed it, wrote a comparison tool, and labelled the results with the source. The identity with the Monash file is still unverified.
3. **Summaries that outran the numbers.** The text templates for the overfitting analysis claimed "underfits rather than overfits" and "regularisation as the cure"; the numbers contradicted both. A sentence in the error analysis said the advantage "comes mostly from windows with holidays" while the computed gain was still 15.6% in windows without holidays; a sentence in the business summary said the first-week effect "is not a flaw of the method" without evidence. All were rewritten so that the wording follows conditions checked in code, or softened.
4. **Chart and check artifacts.** The payday panel first coloured days by day number (inexact for months with 28-30 days); the network chart showed a fake collapse on days when only three ATMs reported; a heat-map claimed a sort order it did not use. The per-ATM data-quality checks missed a network-wide abnormal day, which was found only through the error analysis and then covered by a new SQL check.
5. **Mistakes in the AI's own tests** (a wrong expected value, a loop that unpacked the wrong tuple, a missing call) were caught by running them.
6. **An initial chat remark understated the number of data-feed outage days** (it quoted the three largest); the SQL check found nine.
7. **A package-manager ID** for installing Python on Windows could not be verified (the GitHub API returned an error), so it was not recommended.
8. **Process:** two choices were made after seeing results and are disclosed in `docs/decisions.md`: the Ridge penalty grid was extended once because its best value sat at the edge (development windows only, before the hold-out), and the wider boosting grid suggested by the overfitting analysis was deliberately *not* applied after the hold-out had been seen.

## 5. Data-privacy rules followed

- Only public data (NN5 competition data, CC BY 4.0, and public bank-holiday information); no personal, customer or confidential data.
- No credentials, tokens or internal information were put into prompts or files; the repository contains none.
- Amounts are in the data's own units; no real-world bank figures are used.

## 6. Owner review checklist (to be completed by the repository owner)

Tick only what you have really done; this log is part of the honest record.

- [ ] I read every module in `src/atmcast` and can explain it without the code in front of me.
- [ ] I ran `make test` locally and all tests pass.
- [ ] I ran `python -m atmcast.loader compare-sources` (or looked at the CI job `verify-sources`) and know whether the two data sources are identical.
- [ ] I opened the Excel workbook and the PowerPoint deck and checked a few numbers against `reports/tables`.
- [ ] I can explain: data leakage, the direct multi-step strategy, rolling-origin evaluation, WAPE/MASE, why the hold-out was kept separate, and the limitations in the README.
- [ ] I did the mock interview.

## 7. How I would use approved AI assistants responsibly at work

- Use only the tools my employer has approved, with the approved account type, and follow the data policy: no customer data, no confidential volumes, no credentials or internal system details in prompts; use public or anonymised examples.
- Treat AI output as a draft from a fast junior colleague: read it, run it, test it. Ask for tests, and write my own checks for anything important (for example a leakage test for a forecasting pipeline).
- Keep every number traceable to code; never paste a figure from a chat into a report without reproducing it.
- Verify facts that can change (library versions, APIs, regulations) against the primary source.
- Keep a short log of what was asked and what was used, and say in documentation which parts were AI-assisted.
- Stay accountable for the result: if I cannot explain a piece of code or a number, it does not go into production or into a report.
