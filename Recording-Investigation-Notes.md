# Recording Investigation Notes

This wiki is the home for **investigations and findings** — empirical hardware research, debugging sessions, reverse-engineering notes, and the conclusions that inform the code but don't belong in the architecture docs.

## What goes where

| Content | Location |
|---------|----------|
| Architecture, components, how-to (setup/deploy/test), API reference, conventions | `AGENTS.md` / `README.md` (in the repo) |
| Empirical findings, hardware experiments, "we tried X and learned Y", debugging post-mortems, reverse-engineered formats, feasibility verdicts | **This wiki** |

Rule of thumb: if it answers *"how does the code work / how do I run it"* it belongs in `AGENTS.md`. If it answers *"what did we discover about the hardware/runtime and why is the code shaped this way"* it belongs here.

`AGENTS.md` keeps only a short pointer to this wiki (see its "Research & Investigations" note), not the findings themselves.

## How to add a finding

1. **Pick the page.** Add to an existing topic page if it fits ([NPU Inference Optimization](NPU-Inference-Optimization), [NPU Parallelism and Eagle-3 Feasibility](NPU-Parallelism-and-Eagle3-Feasibility)). For a self-contained debugging session or a new topic, create a new page.
2. **Name debugging sessions by date + topic:** `<Topic>-Debugging-Session-YYYY-MM-DD` (e.g. `Eagle3-Debugging-Session-2026-06-11`).
3. **Link it from [Home](Home)** under "Investigations & Findings".
4. **Cross-link** related pages with `[Title](Page-Name)` so findings that revise earlier conclusions point at each other (e.g. a reality-check that supersedes a feasibility estimate).
5. **When a finding revises an older note, don't silently overwrite it** — add a dated callout (`> **Reality check (YYYY-MM-DD):** …`) so the original context and the correction both survive.

## What makes a good finding entry

- **State the conclusion first**, then the evidence. Future readers want the verdict, not a transcript.
- **Include the numbers** — measured latencies, sizes, acceptance rates, offsets — with the model/board they came from. "Validated at 3.73×" is useless without "(RK3576, k=8, 80% accept)".
- **Record the method** when it was non-obvious (isolated probe vs live trace, which `/sys` node, which IPC field). It's how the next person reproduces or distrusts the result.
- **Note what's verified vs assumed vs pending.** Mark on-board-validated results distinctly from simulations or estimates.
- **Reference the code** by `file:symbol` so the finding stays anchored as the code moves.

## Editing the wiki

The wiki is a git repo: `https://github.com/oRKLLM/oRKLLM.wiki.git`. Clone it, edit the `.md` files, commit, push — or edit pages directly in the GitHub web UI. Page file names map to titles with hyphens rendered as spaces; `Home.md` is the landing page.
