# Nonogram solver — make.fun nonogram-solver-01-run-20261202

Portfolio solver (Node 22, no dependencies):

- Exact line DP (forward/backward placement DP) with work-queue propagation.
- Belief propagation over line-automaton factors (plain + reinforced, consensus
  runs) guiding min-conflicts local search on exact line-DP flip costs.
- Large-neighborhood repair: assumption-based CDCL (line-GAC propagation,
  watched nogood clauses, 1UIP learning, Luby restarts) with nogood-guided
  local-search repair and minimized-core freeing.
- Multi-seed CDCL portfolio and a band beam search (exact column-automaton DP
  across rows with meet-in-the-middle and gap beam) for the hardest grids.

All search is budgeted by deterministic work units (no wall clock), so two
runs produce byte-identical output. Every instance always gets a
format-valid grid.
