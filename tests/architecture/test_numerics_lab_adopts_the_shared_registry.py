"""numerics-lab ADOPTS the family rules registry: every rule is enforced here by a named mechanism, or absent.

``dev_lab.dev.rules`` holds the one canonical statement of each rule; ``assert_adopted`` resolves every
rule claimed here against a TRACKED mechanism in this tree and refuses a rule neither claimed nor declared
absent. It proves the accounting, not that the mechanisms pass -- that is the suite's business.

numerics-lab is a LIBRARY on the family branch flow: lanes merge into ``integrate/main``, and ``main`` moves
by ``integrate promote`` on a full forge PASS.
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

from dev_lab.dev.profile import RepoProfile
from dev_lab.dev.rules import Adoption, LintRule, TestPath, assert_adopted

_ROOT: Final = Path(__file__).resolve().parents[2]

_PROFILE: Final = RepoProfile(
    app_name='numerics_lab', package='numerics_lab', root=_ROOT, lint_config=_ROOT / 'pyproject.toml'
)

_BRANCHES: Final = TestPath('tests/architecture/test_the_branches_are_the_declared_set.py')
_HOOKS: Final = TestPath('tests/architecture/test_the_hooks_are_the_family_base.py')

_MECHANISMS: Final = {
    'PROJECT-FILES-HAVE-ONE-SOURCE': (TestPath('tests/architecture/test_the_family_config_is_rendered.py'),),
    'RETIRED-NAMES-REGISTERED': (TestPath('tests/architecture/test_retired_names_stay_retired.py'),),
    # Adopted 2026-11-13 (user ruling): the checkpoint reader keeps only the current envelope.
    'FORMATS-MIGRATE-ONCE': (TestPath('tests/unit/test_an_older_checkpoint_file_is_refused_by_name.py'),),
    'NO-LAZY-IMPORT': (LintRule(code='PLC0415'),),
    'ONE-BRANCH-PER-SESSION': (_BRANCHES,),
    'MERGE-OR-DELETE': (_BRANCHES,),
    'MERGE-DEVIATIONS-NAMED': (_HOOKS,),
    'MERGE-RESOLUTION-DECLARED': (_HOOKS,),
    'PUBLISH-IS-THE-LOCAL-REF': (_HOOKS,),
    'SESSION-HISTORY-ONLY-GROWS': (_HOOKS,),
    'INTEGRATION-IS-MERGES-ONLY': (_HOOKS,),
    'ORIGIN-HOLDS-ONLY-DECLARED-BRANCHES': (_HOOKS,),  # the same `session-branch` pre-push row (dev-lab ea264f8)
    'PUSHED-HEAD-CARRIES-ITS-TASK': (_HOOKS,),  # adopted 2026-11-18: the same `session-branch` pre-push row
    'LATEST-DEPENDENCIES': (_HOOKS,),
    # Adopted 2026-10-21 with the lab-commons a04f7ab relock: both are the forge's server-side steps
    # (dev_lab.dev.forgemerge, dev_lab.dev.forgereview) over a repo whose integrator table declares
    # `pr_merges_since`; numerics-lab declares it, so its PRs merge and are reviewed by the kit alone.
    'INTEGRATION-TAKES-ONLY-FORGE-MERGES': (
        TestPath('pyproject.toml'),
        TestPath('tests/architecture/test_this_repo_declares_the_one_pr_flow.py'),
    ),
    'PR-REVIEW-IS-ONE-SHOT-ADVICE': (TestPath('pyproject.toml'),),
    # Adopted 2026-10-23 with the move to dev-lab: the PR-flow rows are the forge's own admission and carry
    # steps (dev_lab.dev.pradmit, dev_lab.dev.forgecarry) over the same declared integrator table.
    'NO-STACKED-PRS': (TestPath('pyproject.toml'),),
    'DOCS-ONLY-CARRIES': (TestPath('pyproject.toml'),),
    # Adopted 2026-11-03 with dev-lab integrate/main: three more PR-flow rows of the forge's own admission over
    # the same declared integrator table (a PR opens as a draft, forge writes go through its doors, no push
    # lands on a merged PR -- retired 2026-11-08 by dev-lab, see LANDED-BRANCH-CONTINUES below).
    'DRAFT-UNTIL-READY': (TestPath('pyproject.toml'),),
    'FORGE-DOORS-ARE-CONSENT': (TestPath('pyproject.toml'),),
    # Adopted 2026-11-08 with dev-lab: a push onto a landed branch is carried by a continuation PR, opened by
    # the rendered `continue.yml` push job.
    'LANDED-BRANCH-CONTINUES': (TestPath('.github/workflows/continue.yml'),),
    # Adopted 2026-11-08 with dev-lab: the base pre-push row `closed-push` this pyproject's hooks table runs.
    'NO-PUSH-ONTO-A-CLOSED-PR': (TestPath('pyproject.toml'),),
    # Adopted 2026-11-07 with dev-lab: the base pre-push row `pr-current` this pyproject's hooks table runs.
    'PR-HEAD-IS-CURRENT': (TestPath('pyproject.toml'),),
    # Adopted 2026-11-13 (user ruling): the base pre-push row `milestone-base` this pyproject's hooks table runs.
    'BASE-HOLDS-THE-MILESTONE': (TestPath('pyproject.toml'),),
    'VERSION-TAG-NEEDS-APPROVAL': (TestPath('pyproject.toml'),),
    # Adopted 2026-11-24 with dev-lab cbecf58a: the same milestonebase pre-push row refuses a non-version tag.
    'ONLY-VERSION-TAGS': (TestPath('pyproject.toml'),),
    # Adopted 2026-11-26 with the adopt-dev-lab-1126 relock: verify's family checks read layout.toml's [layout]
    # (the tree and its formats) and pyproject's [tool.dev_lab.env] (no read outside an entry).
    'DECLARED-LAYOUT': (TestPath('layout.toml'),),
    'ONE-FORMAT-PER-NEED': (TestPath('layout.toml'),),
    'ENV-IS-READ-ONCE': (TestPath('pyproject.toml'),),
    # Adopted 2026-10-26 with dev-lab c9eaa7f: the agent guard ships in every family repo; the rendered
    # `.claude/hooks/deny-rules.json` refuses these, each by its own rule, and the test pins it live.
    **dict.fromkeys(
        (
            'AGENT-GUARD',
            'SUBAGENT-NO-PUSH',
            'WORKTREES-STAY-INSIDE',
            'REPORTS-LIVE-IN-MEMORY',
            'INJECTED-TEXT-IS-PROGRESSIVE',
            # Adopted 2026-10-29 with dev-lab e8b8991: the guard refuses a raw recursive delete, and its
            # wiring (pinned live by the same test) runs `dev_lab.dev.pushwatch` on PostToolUse.
            'RECURSIVE-DELETE',
            'PUSHED-HEAD-IS-WATCHED',
            'TASK-HEARS-ITS-FORGE-EVENTS',
            # Adopted 2026-11-07 with dev-lab 8c4ab734: the guard refuses a write outside the checkout.
            'WRITES-STAY-IN-THE-TREE',
            # Adopted 2026-11-13 (user ruling): the same live wiring runs `dev_lab.dev.walls` post-tool and stop.
            'WALLS-ARE-RECORDED',
            # Adopted 2026-11-17 with dev-lab integrate/main: the engine refuses a journal line citing an
            # ephemeral path, and a subagent's heavy or full selection, each by its own rule.
            'TRACKED-CITES-NO-EPHEMERAL',
            'HEAVY-IS-THE-MAIN-SESSIONS',
            # Adopted 2026-11-18 with the {python} relock: the rendered wiring refuses a hook row over the
            # five-second budget unless detached, and this live-guard test fails when the wiring differs.
            'HOOK-UNDER-FIVE-SECONDS',
            # Adopted 2026-11-22 with dev-lab 77ef8452: the rendered deny rows refuse code written under output/
            # and a hash-like worktree name, and the same live wiring's Stop hook sends back a final message
            # naming an image by a relative path.
            'OUTPUT-HOLDS-NO-CODE',
            'WORKTREE-NAMES-ITS-TASK',
            'IMAGES-BY-ABSOLUTE-PATH',
            # Adopted 2026-11-26 with the adopt-dev-lab-1126 relock: the rendered deny rows refuse a ledger write
            # past its door and a backup copy under output/ or scratch/.
            'LEDGER-WRITES-THROUGH-ITS-DOOR',
            'NO-BACKUP-COPIES',
            'RECORDS-NEVER-LAND-IN-SCRATCH',  # rendered by the b7edfd8e relock
        ),
        (TestPath('tests/architecture/test_the_agent_guard_is_live.py'),),
    ),
    # Adopted 2026-11-20 with dev-lab 2adcab2: `[tool.dev_lab.dep] extras` is the one declaration; the rendered
    # workflows sync only it (ciworkflows refuses an `--all-extras` at render) and the render test pins them.
    # Adopted 2026-12-14 (user ruling D118): the kit's own check (dev_lab.dev.nativewheels, run by the family
    # plugin on a maturin checkout) reads this pyproject's [tool.dev_lab.native] wheels; the rendered workflow
    # builds them.
    'NATIVE-WHEELS-DECLARED': (TestPath('pyproject.toml'), TestPath('.github/workflows/wheels.yml')),
    'ALL-EXTRAS-REFUSED': (
        TestPath('pyproject.toml'),
        TestPath('tests/architecture/test_the_ci_workflow_is_rendered.py'),
    ),
}

#: Rules with no mechanism in this tree today, BY NAME -- deriving it from ``RULES`` would silently absorb a
#: rule added upstream instead of making this repo decide. A rule leaves by gaining a mechanism above.
_ABSENT: Final = frozenset({
    # Enforced by the kit's own commands on this repo's declaration, with no test of this tree's: forge,
    # verdicts, integration and promotion.
    'VERDICT-BAR-IS-THE-INCREMENT', 'NETWORK-RETRY-THEN-REPORT', 'SHARED-CHECKOUT', 'FORGE-THROUGH-THE-DOOR',
    'VERDICT-AS-STATUS', 'ISSUE-IS-INTENT', 'AUTO-MODE-RUNS-THE-DOORS', 'VERDICTS-FROM-THE-FORGE',
    'MAIN-SESSION-PUBLISHES', 'ONE-BOX-ONE-LOCK',
    'DOWNSTREAM-SYNCS-INTEGRATION', 'PRS-TARGET-INTEGRATION', 'TRUNK-MOVES-BY-FAST-FORWARD',
    'ONE-WRITER-PER-SESSION-BRANCH',
    # The environment: shims are installed per box.
    'HOOKS-ARE-WIRED', 'INSTALL-DOOR-DELIVERS-THE-DECLARATION', 'ENV-MUTATION-THROUGH-THE-DOOR',
    # Domain and measurement rules with no subject in a pure numerics engine.
    'IMPLEMENT-EVERYTHING', 'BAR-IS-A-CONSTANT', 'UNITS-GO-THROUGH-PINT', 'TOLERANCE-CARRIES-A-UNIT',
    'REGISTRY-OWNS-THE-DECISION', 'PRODUCTION-ENTRY-POINT', 'UNSUPPORTED-RAISES', 'REFUSAL-NAMES-THE-REMEDY',
    'NO-REFLECTION', 'PUBLIC-SURFACE-DECLARED', 'FIX-THE-CAUSE',
    # Docs and memory: no rules pages, injected docs or dated-memory guard in this repo yet.
    'DOCS-SPLIT', 'MEMORY-SHAPE', 'INJECTED-DOC-WIDTH-CEILING',
    # Code placement and scratch: one python/ and one tests/ tree, no scratch.
    'CODE-IN-CODE-ROOTS', 'SCRATCH-IS-NEVER-COMMITTED', 'STRAY-FILE-REFUSED', 'SPLIT-BY-CONCEPT',
    # Meta-rules about guards: carried by the family's shared bodies.
    'DECLARATION-LIES', 'PLANTED-CONTROL', 'FLOOR-ON-EVERY-SCAN', 'ESCAPE-HATCH-CEILING', 'RATCHET-TWO-SIDES',
    'NAMED-SETS-NOT-COUNTS', 'XFAIL-NOT-SKIP', 'MODULE-SIZE-ALARM',
    # Hosts: numerics-lab deploys no host role, so it runs no scheduler to restrict, and declares no ssh endpoint.
    'SCHEDULER-ONLY-FOR-SERVING', 'SSH-HOST-KEY-DECLARED',
    # Gained 2026-11-26 with the adopt-dev-lab-1126 relock, none with a mechanism here yet. Opt-in declarations this
    # repo does not make ([tool.dev_lab.layers], [tool.dev_lab.native], dependencies.toml):
    'ZERO-CORE-CHANGE', 'NATIVE-FIRST', 'OWNER-DAG', 'NO-DETOUR',
    # Forge- and host-side (the merge refuses an unmeasured crate; red integration is the forge's policy; machines
    # meet through it): nothing in this tree carries them.
    'MEASURE-BEFORE-PORTING', 'RED-INTEGRATION-MERGES', 'MACHINES-MEET-ONLY-THROUGH-THE-FORGE',
    # No goldens rewritten with a quote, no unit-carrying config keys, no secret-scan or prior-art hook wired here.
    'BASELINE-REWRITE-QUOTED', 'CONFIG-VALUES-CARRY-UNITS', 'NEVER-LOG-SECRETS', 'PRIOR-ART-FIRST',
    # Gained with the dev-lab f7e18361 relock: no evidence-reference scan runs here yet, and four test docstrings
    # still cite an ignored path (dev_lab.dev.famtests.evidencerefs names them); adopting it moves that evidence.
    'EVIDENCE-OUTLIVES-OUTPUT',
    # Gained 2026-12-01 with the py314 relock, none with a mechanism in this tree yet: forge- and host-side policy
    # (break-glass evidence, the reviewer, evidence at head, tests on Actions, one owner per branch, one login
    # poller, one PR per task), no synced share folder declared, and no worktree-nesting scan wired here
    # (dev_lab.dev.famtests.worktreeplace offers one).
    'BREAK-GLASS-NEEDS-EVIDENCE', 'D323-REVIEWER', 'EVIDENCE-AT-HEAD', 'GITHUB-TESTS-ON-ACTIONS',
    'ONE-BRANCH-ONE-OWNER', 'ONE-LOGIN-POLLER', 'ONE-PR-PER-TASK', 'SHARE-FOLDER-HOLDS-DATA',
    'WORKTREES-DO-NOT-NEST',
    # Gained with dev-lab 865e22da. These concern task-ledger planning, allocation and
    # closure; this lab has no local mechanism that enforces their ledger semantics.
    'CLOSE-ON-VERIFIED-ORIGIN', 'INTEGRATOR-PLANS-AND-DECIDES', 'ONE-TASK-ONE-OWNER-FAN-OUT',
    'PRIOR-DECISIONS-FIRST',
    # Gained with the cargo-producer relock: seat workflow over the task ledger and the session start (work from
    # the queue, never stop, assign by module, rulings before asking, PROPOSED before commit, stacked-on declared,
    # the hooks-live banner); the kit's task, forge and session doors carry them, with no mechanism in this tree.
    'WORK-FROM-THE-QUEUE', 'NEVER-STOP', 'ASSIGN-BY-MODULE', 'CHECK-RULINGS-BEFORE-ASKING',
    'PROPOSED-BEFORE-COMMIT', 'STACKED-ON-DECLARED', 'HOOKS-LIVE-OR-LOUD',
    # Gained 2026-12-14 with the relock to the current kit (user ruling D118): the user's channel authority, the
    # access/allocation split of host config, a push waiting on its land and a red tip stopping merges are session,
    # ledger and forge policy carried by the kit's doors, with no mechanism in this tree.
    'CHANNEL-IS-THE-USER', 'CONFIG-IS-ACCESS-TASK-IS-ALLOCATION', 'PUSH-WAITS-FOR-ITS-LAND', 'TIP-RED-STOPS-MERGES',
})  # fmt: skip

#: The size of the absent set at adoption (2026-10-18: 47; 2026-10-23: 50, the three rules the registry gained
#: with the dev-lab split, none with a mechanism here yet); lowering it is the only legal edit.
#: Lowered to 45 on 2026-10-26: the agent guard took AGENT-GUARD and the four rules it refuses.
#: Lowered to 44 on 2026-11-07: SCRIPT-MATCHES-LANGUAGE is always on (dev_lab.dev.famtests.alwayson).
#: Raised to 45 on 2026-11-20: dev-lab 2adcab2 added SCHEDULER-ONLY-FOR-SERVING, a host-deploy rule with no
#: subject in this engine.
#: Held at 45 on 2026-11-22: dev-lab 77ef8452 added SSH-HOST-KEY-DECLARED (no ssh endpoint is declared here),
#: which fills the ceiling exactly.
#: Raised to 56 on 2026-11-26: the adopt-dev-lab-1126 relock added the eleven rules named in the set's last
#: block, none with a mechanism in this tree.
#: Raised to 57 on 2026-11-26: the dev-lab f7e18361 relock added EVIDENCE-OUTLIVES-OUTPUT, not yet scanned here.
#: Raised to 66 on 2026-12-01: the py314 relock added the nine rules named in the set's last block.
#: Raised to 70 for the four named task-ledger rules gained with 865e22da; not for existing rules.
#: Raised to 77 for the seven seat-workflow rules gained with the cargo-producer relock; not for existing rules.
#: Raised to 81 on 2026-12-14 (user ruling D118) for the four rules gained with the current-kit relock; the fifth,
#: NATIVE-WHEELS-DECLARED, is adopted above.
_ABSENT_CEILING: Final = 81


def test_every_rule_is_enforced_or_declared_absent() -> None:
    assert_adopted(_PROFILE, Adoption(app_name='numerics_lab', mechanisms=_MECHANISMS, declared_absent=_ABSENT))


def test_the_absent_set_does_not_grow() -> None:
    assert len(_ABSENT) <= _ABSENT_CEILING, sorted(_ABSENT)


def test_no_rule_is_both_enforced_and_absent() -> None:
    assert not (_ABSENT & frozenset(_MECHANISMS))
