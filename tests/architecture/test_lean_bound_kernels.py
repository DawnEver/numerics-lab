"""Every Lean proof module under ``proofs/lean/Numerics/`` binds live Rust code, is imported in ``Numerics.lean``,
and contains zero unproven escapes (``sorry``, ``admit``, ``axiom``, ``native_decide``).

Proof modules outside ``Foundations/`` must declare a ``Bound kernel:`` block in their module doc header (``/-! ... -/``)::

    Bound kernel:
    - `crates/numerics/src/<module>/<file>.rs`: `fn_name`, `Type::method`

``Foundations/`` holds shared definitions and lemmas only, so it carries no ``Bound kernel:`` block, while still
being checked for import into ``Numerics.lean`` and zero escapes.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Final

_ROOT: Final = Path(__file__).resolve().parents[2]
PROOFS_DIR: Final = 'proofs/lean/Numerics'
FOUNDATIONS_PREFIX: Final = f'{PROOFS_DIR}/Foundations/'
ROOT_ENTRY: Final = 'proofs/lean/Numerics.lean'

_HEADER = re.compile(r'/-!(.*?)-/', re.DOTALL)
_PHRASE = re.compile(r'Bound kernels?\b')
_LINE = re.compile(r'- `(?P<path>crates/[^`@]+\.rs)`: (?P<names>`[^`]+`(?:, `[^`]+`)*)')
_NAME = re.compile(
    r'(?:(?:[A-Za-z_][A-Za-z0-9_]*::)*(?P<owner>[A-Za-z_][A-Za-z0-9_]*)::)?(?P<name>[A-Za-z_][A-Za-z0-9_]*)'
)
_IMPORT = re.compile(r'^\s*import\s+(?P<mod>Numerics(?:\.[A-Za-z0-9_]+)+)\s*$', re.MULTILINE)
_FORBIDDEN_LEAN = re.compile(r'\b(?:sorry|admit|axiom|native_decide)\b')

_IMPL = re.compile(r'^[ \t]*(?:unsafe\s+)?impl\b(?P<head>[^{;]*)\{', re.MULTILINE)
_FN = re.compile(r'\bfn\s+(?P<name>\w+)')
_NOT_RUST_CODE = re.compile(r'//[^\n]*|/\*.*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\\\'])\'', re.DOTALL)

AMBIGUOUS = 'ambiguous'


def _strip_lean_comments_and_strings(text: str) -> str:
    """Strip Lean line comments (``-- ...``), nested block comments (``/- ... -/``), and string literals."""
    out: list[str] = []
    i = 0
    n = len(text)
    depth = 0
    while i < n:
        if depth > 0:
            if text.startswith('/-', i):
                depth += 1
                i += 2
            elif text.startswith('-/', i):
                depth -= 1
                i += 2
            else:
                if text[i] == '\n':
                    out.append('\n')
                i += 1
            continue
        if text.startswith('/-', i):
            depth = 1
            i += 2
            continue
        if text.startswith('--', i):
            nl = text.find('\n', i)
            if nl == -1:
                break
            out.append('\n')
            i = nl + 1
            continue
        if text[i] == '"':
            i += 1
            while i < n and text[i] != '"':
                if text[i] == '\\':
                    i += 2
                else:
                    i += 1
            i += 1
            out.append('""')
            continue
        out.append(text[i])
        i += 1
    return ''.join(out)


def _close_rust_brace(text: str, start: int) -> int:
    depth, end = 1, start
    while depth and end < len(text):
        literal = _NOT_RUST_CODE.match(text, end)
        if literal:
            end = literal.end()
            continue
        depth += {'{': 1, '}': -1}.get(text[end], 0)
        end += 1
    return end


def _impl_type(head: str) -> str:
    head = re.sub(r'^\s*<(?:[^<>]|<[^<>]*>)*>', '', head)
    head = re.split(r'\bwhere\b', head)[0]
    target = re.split(r'\bfor\b', head)[-1].strip()
    target = re.sub(r'<.*', '', target).strip()
    return target.rsplit('::', 1)[-1]


def _rust_fns(text: str) -> list[tuple[str, str]]:
    spans = [(m.end(), _close_rust_brace(text, m.end()), _impl_type(m['head'])) for m in _IMPL.finditer(text)]
    return [(m['name'], next((ty for a, b, ty in spans if a <= m.start() < b), '')) for m in _FN.finditer(text)]


def _resolve_rust_fn(fns: list[tuple[str, str]], name: str) -> str | None:
    owner, _, bare = name.rpartition('::')
    if owner:
        return name if (bare, owner) in fns else None
    same = [o for n, o in fns if n == bare]
    if len(same) == 1:
        return f'{same[0]}::{bare}' if same[0] else bare
    if same.count('') == 1:
        return bare
    return AMBIGUOUS if same else None


def _parse_blocks(header: str) -> tuple[list[tuple[str, list[str]]], list[str]]:
    lines = header.splitlines()
    bound: list[tuple[str, list[str]]] = []
    bad: list[str] = []
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if line == 'Bound kernel:':
            i += 1
            start = len(bound)
            while i < len(lines) and lines[i].strip():
                match = _LINE.fullmatch(lines[i].strip())
                if match:
                    names = [_NAME.fullmatch(n.strip('`')) for n in match['names'].split(', ')]
                    if all(names):
                        bound.append((
                            match['path'],
                            [f'{n["owner"]}::{n["name"]}' if n['owner'] else n['name'] for n in names if n],
                        ))
                        i += 1
                        continue
                bad.append(lines[i].strip())
                i += 1
            if len(bound) == start:
                bad.append('Bound kernel: (empty block)')
            continue
        if _PHRASE.search(line):
            bad.append(line)
        i += 1
    return bound, bad


def check_lean_proofs(root: Path) -> list[str]:
    """Validate every Lean file under ``proofs/lean/Numerics`` against kernel bindings, imports, and escape bans."""
    problems: list[str] = []
    proofs_base = root / PROOFS_DIR
    entry_file = root / ROOT_ENTRY
    if not entry_file.is_file():
        return [f'missing root Lean library file {ROOT_ENTRY}']
    if not proofs_base.is_dir():
        return [f'missing Lean module directory {PROOFS_DIR}']

    entry_code = _strip_lean_comments_and_strings(entry_file.read_text(encoding='utf-8'))
    imported_modules = {m['mod'] for m in _IMPORT.finditer(entry_code)}

    lean_files = sorted(proofs_base.rglob('*.lean'))
    if not lean_files:
        problems.append(f'{PROOFS_DIR}: contains no .lean modules')

    for proof in lean_files:
        rel = proof.relative_to(root).as_posix()
        mod_parts = proof.relative_to(root / 'proofs/lean').with_suffix('').parts
        mod_name = '.'.join(mod_parts)
        if mod_name not in imported_modules:
            problems.append(f'{rel}: module `{mod_name}` is not imported in {ROOT_ENTRY}')

        raw = proof.read_text(encoding='utf-8')
        code_only = _strip_lean_comments_and_strings(raw)
        problems.extend(
            f'{rel}: contains forbidden escape `{esc.group(0)}`' for esc in _FORBIDDEN_LEAN.finditer(code_only)
        )

        header_match = _HEADER.search(raw)
        is_foundation = rel.startswith(FOUNDATIONS_PREFIX)
        if header_match is None:
            if not is_foundation:
                problems.append(f'{rel}: missing `/-! ... -/` module header with `Bound kernel:` block')
            continue

        bound, bad = _parse_blocks(header_match.group(1))
        problems.extend(f'{rel}: `{line}` violates `Bound kernel:` header grammar' for line in bad)

        if is_foundation:
            if bound:
                problems.append(f'{rel}: Foundations module must not carry a `Bound kernel:` block')
            continue

        if not bound and not bad:
            problems.append(f'{rel}: non-Foundations proof module must declare a `Bound kernel:` block')

        for rs_rel, names in bound:
            rs_file = root / rs_rel
            if not rs_file.is_file():
                problems.append(f'{rel}: bound Rust path `{rs_rel}` does not exist')
                continue
            fns = _rust_fns(rs_file.read_text(encoding='utf-8'))
            for name in names:
                resolved = _resolve_rust_fn(fns, name)
                if resolved is None:
                    problems.append(f'{rel}: `{rs_rel}` defines no fn `{name}`')
                elif resolved == AMBIGUOUS:
                    problems.append(
                        f'{rel}: `{name}` in `{rs_rel}` is defined in multiple impls; qualify `Type::{name}`'
                    )

    return problems


def _plant(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding='utf-8')


def test_live_lean_proof_modules_bind_valid_rust_kernels_and_contain_no_escapes() -> None:
    assert check_lean_proofs(_ROOT) == []


def test_planted_violations_are_refused(tmp_path: Path) -> None:
    _plant(
        tmp_path,
        {
            'crates/numerics/src/m.rs': (
                'pub fn good_kernel(x: f64) -> f64 { x }\n'
                'impl Alpha { pub fn dup(x: f64) -> f64 { x } }\n'
                'impl Beta { pub fn dup(x: f64) -> f64 { x } }\n'
            ),
            ROOT_ENTRY: (
                'import Numerics.Foundations.Base\n'
                'import Numerics.Mod.Good\n'
                'import Numerics.Mod.BadEscape\n'
                'import Numerics.Mod.DeadFn\n'
                'import Numerics.Mod.Ambiguous\n'
            ),
            f'{PROOFS_DIR}/Foundations/Base.lean': '/-! Shared defs. -/\ndef idR (x : Nat) : Nat := x\n',
            f'{PROOFS_DIR}/Mod/Good.lean': (
                '/-!\nBound kernel:\n- `crates/numerics/src/m.rs`: `good_kernel`, `Alpha::dup`\n-/\n'
                '-- sorry inside a comment is ignored\n'
                'theorem t : 1 = 1 := rfl\n'
            ),
            f'{PROOFS_DIR}/Mod/BadEscape.lean': (
                '/-!\nBound kernel:\n- `crates/numerics/src/m.rs`: `good_kernel`\n-/\n'
                'theorem broken : 1 = 2 := by sorry\n'
            ),
            f'{PROOFS_DIR}/Mod/DeadFn.lean': (
                '/-!\nBound kernel:\n- `crates/numerics/src/m.rs`: `missing_fn`\n-/\ntheorem ok : 1 = 1 := rfl\n'
            ),
            f'{PROOFS_DIR}/Mod/Ambiguous.lean': (
                '/-!\nBound kernel:\n- `crates/numerics/src/m.rs`: `dup`\n-/\ntheorem ok2 : 1 = 1 := rfl\n'
            ),
            f'{PROOFS_DIR}/Mod/Unimported.lean': 'theorem stray : 1 = 1 := rfl\n',
        },
    )
    problems = check_lean_proofs(tmp_path)
    assert any('BadEscape.lean: contains forbidden escape `sorry`' in p for p in problems), problems
    assert any('DeadFn.lean: `crates/numerics/src/m.rs` defines no fn `missing_fn`' in p for p in problems), problems
    assert any(
        'Ambiguous.lean: `dup` in `crates/numerics/src/m.rs` is defined in multiple impls' in p for p in problems
    ), problems
    assert any('Unimported.lean: module `Numerics.Mod.Unimported` is not imported' in p for p in problems), problems
    assert any('Unimported.lean: missing `/-! ... -/` module header' in p for p in problems), problems
    assert not any('Good.lean' in p or 'Base.lean' in p for p in problems), problems
