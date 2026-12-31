"""AGENT-GUARD: numerics-lab's agent guard is live, ships the declared rules, and refuses each shape BY ITS rule.

The declaration is `scripts/deny_rules.py`; the bodies are `dev_lab.dev.famtests.agentguard`.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

import pytest
from dev_lab.dev.famtests import agentguard, injectedtext
from dev_lab.dev.hooks import DENY_RULES

_ROOT: Final = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / 'scripts'))
from deny_rules import ADOPTION  # noqa: E402

#: THE FLOOR, BY NAME: the rules numerics-lab ships (adopted with dev-lab c9eaa7f).
_SHIPPED: Final = frozenset({
    # Gained 2026-11-07 with dev-lab (consent credentials): an agent never types a consent code.
    'COMMIT-HOOKS-RUN',  # 2026-11-13 dev-lab 61560e40
    'CONSENT-CODE-FROM-THE-USER',  # 2026-11-08 dev-lab: replaces CONSENT-CODE-NEVER-TYPED (user ruling)
    'ARCHIVE-IS-NO-STORE',  # gained 2026-11-24 with dev-lab cbecf58a (relock-family-1124)
    'BACKGROUND-SHELL-IS-BOUNDED',  # 2026-11-17 dev-lab integrate/main: a background shell starts with its bound
    'BARE-INTERPRETER',
    'BARE-PYTHON',
    'BARE-TEST-INVOCATION',
    # Shipped by the shared deny engine with the dev-lab 865e22da relock.
    'BOXED-CARGO',
    'HOOKS-ARE-WIRED',
    'SLEEP-POLL',
    'TASK-AUTHORITY-FROM-THE-HARNESS',
    'CI-CRON-NEEDS-CONSENT',  # 2026-11-17 dev-lab integrate/main: an HPC CI-cron verb is the user's
    'ENVIRONMENT-THROUGH-DEP',  # gained 2026-11-26 with the dev-lab relock in this PR
    'FAMILY-REPO-IS-CHECKED-OUT',  # gained 2026-11-20 with dev-lab 2adcab2c
    'FORGE-WRITE-VIA-CLI',
    'FORGE-WRITE-VIA-GH-API',
    'FORGE-WRITE-VIA-HTTP',
    'GIT-COMMIT-AMEND',
    'GIT-RESET',
    'GIT-STAGE-EVERYTHING',
    'GIT-STASH',
    'HARNESS-OUTPUT-IS-NO-RECORD',  # gained 2026-12-26 with the dev-lab 155d94fc relock
    'HEAVY-IS-THE-MAIN-SESSIONS',  # 2026-11-17 dev-lab integrate/main: a subagent runs no heavy or full selection
    'HPC-THROUGH-THE-DOOR',  # gained 2026-11-07 with dev-lab 8c4ab734
    'LEDGER-WRITES-THROUGH-ITS-DOOR',  # gained 2026-11-26 with the adopt-dev-lab-1126 relock
    'MACHINE-FILE-IS-RENDERED',  # gained 2026-11-20 with dev-lab 2adcab2c
    'NO-BACKUP-COPIES',  # gained 2026-11-26 with the adopt-dev-lab-1126 relock
    'MAIN-CHECKOUT-STAYS-ON-INTEGRATION',  # gained 2026-12-13 with the dev-lab integrate/main relock
    'MAIN-ONLY-DOOR',  # gained 2026-11-22 with dev-lab 77ef8452
    'OUTPUT-HOLDS-NO-CODE',  # gained 2026-11-22 with dev-lab 77ef8452
    'PUSH-FORCE',
    'PUSH-NO-VERIFY',
    'REMOTE-WRITE-THROUGH-A-DOOR',  # gained 2026-11-08 with dev-lab (agentpolicy)
    'PUSH-REMOTE-DELETE',
    'PYTHON-STDIN',  # gained 2026-12-26 with the dev-lab 155d94fc relock
    'RECURSIVE-DELETE',  # gained 2026-10-29 with dev-lab e8b8991
    'RECURSIVE-GREP',
    'RECORDS-NEVER-LAND-IN-SCRATCH',  # rendered by the b7edfd8e relock
    'REPORTS-LIVE-IN-MEMORY',
    'SESSION-WORKTREE-CAP',  # gained 2026-12-13 with the dev-lab integrate/main relock
    'STATUS-VIA-DOORS',
    'SUBAGENT-NO-PUSH',
    'TRACKED-CITES-NO-EPHEMERAL',  # 2026-11-17 dev-lab: the journal door folded into the deny engine
    'TREE-HAS-A-LIVE-RUN',
    'USER-FROZEN-FILES',  # gained 2026-11-26 with the adopt-dev-lab-1126 relock
    'WORKTREE-BASE-IS-EXPLICIT',
    'WORKTREE-NAMES-ITS-TASK',  # gained 2026-11-22 with dev-lab 77ef8452
    'WORKTREES-STAY-INSIDE',
    'WRITES-STAY-IN-THE-TREE',  # gained 2026-11-07 with dev-lab 8c4ab734
})

_PROSE_ABOUT_A_DENIED_SHAPE: Final = "cat > notes.md <<'MD'\npytest is denied here; use the verdict entry point.\nMD"


def test_the_guard_is_live() -> None:
    agentguard.assert_the_guard_is_live(root=_ROOT)


def test_the_committed_rules_are_the_rendered_rules() -> None:
    agentguard.assert_committed_rules_are_rendered(root=_ROOT, adoption=ADOPTION)


def test_every_rule_is_accounted_for_and_every_remedy_exists() -> None:
    agentguard.assert_every_rule_is_accounted_for(root=_ROOT, adoption=ADOPTION)


def test_every_refusal_fits_the_progressive_budget() -> None:
    injectedtext.assert_refusals_fit(DENY_RULES, ADOPTION.remedies)


def test_the_refusal_budget_still_convicts() -> None:
    injectedtext.assert_the_budget_still_convicts()


def test_the_shipped_set_is_pinned_by_name() -> None:
    agentguard.assert_the_shipped_set_is_pinned(root=_ROOT, declared=_SHIPPED)


@pytest.mark.parametrize(
    ('command', 'rule'),
    [
        ('pytest tests', 'BARE-TEST-INVOCATION'),
        ('python -m pytest -q', 'BARE-TEST-INVOCATION'),
        ('git stash', 'GIT-STASH'),
        ('git reset --hard HEAD', 'GIT-RESET'),
        ('git add .', 'GIT-STAGE-EVERYTHING'),
        ('git push origin main --force-with-lease', 'PUSH-FORCE'),
        ('git push --no-verify', 'PUSH-NO-VERIFY'),
        ('gh issue create --title x --body y', 'FORGE-WRITE-VIA-CLI'),
        ('gh api -X PATCH repos/o/r/issues/7 -f state=closed', 'FORGE-WRITE-VIA-GH-API'),
        ('curl -X POST https://f.example/api/v1/repos/o/r/issues -d @i.json', 'FORGE-WRITE-VIA-HTTP'),
    ],
)
def test_a_forbidden_shape_is_refused_by_the_rule_that_owns_it(command: str, rule: str) -> None:
    agentguard.assert_refused_by(root=_ROOT, command=command, rule=rule)


@pytest.mark.parametrize(
    'command',
    [
        './.venv/Scripts/python.exe -m dev_lab.dev.verify',
        'git push origin main',
        'git worktree add --detach .claude/worktrees/review-fold 1a2b3c4',
        './.venv/Scripts/python.exe -m dev_lab.dev.forge issue create --title x --body y',
        'gh issue list --state open',
        'git add -- python/numerics_lab/__init__.py',
        _PROSE_ABOUT_A_DENIED_SHAPE,
    ],
)
def test_a_sanctioned_shape_is_allowed(command: str) -> None:
    """The other side of the ratchet: a guard that refuses everything passes every arm above."""
    agentguard.assert_sanctioned(root=_ROOT, command=command)
