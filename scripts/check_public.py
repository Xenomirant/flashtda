"""Validate the public source tree without installing the package."""
import ast
from pathlib import Path
import re
import subprocess
import tomllib

root = Path(__file__).resolve().parents[1]
project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
version = project["version"]
module = ast.parse((root / "flashtda/__init__.py").read_text())
assert any(isinstance(n, ast.Assign) and n.targets[0].id == "__version__" and
           ast.literal_eval(n.value) == version for n in module.body)
assert f"version: {version}" in (root / "CITATION.cff").read_text().splitlines()
assert f"## {version} " in (root / "CHANGELOG.md").read_text()
readme = (root / "README.md").read_text()
assert f"releases/tag/v{version}" in readme
assert f'https://pypi.org/project/flashtda/{version}/">PyPI v{version}</a>' in readme

paths = set(subprocess.check_output(["git", "ls-files", "-z"], cwd=root).decode().strip("\0").split("\0"))
errors = []
for name in sorted(paths):
    path = root / name
    if path.is_symlink() or name.startswith(("logs/", "experiments/", "benchmarks/results/queue/", ".env")):
        errors.append(f"unexpected public file {name}")
    if path.suffix != ".md":
        continue
    content = path.read_text(encoding="utf-8")
    links = re.findall(r'\]\(([^)]*)\)', content)
    links += re.findall(r'<(?:a|img|source)\b[^>]*?\b(?:href|src|srcset)="([^"]+)"', content)
    for href in links:
        link = href.split("#")[0]
        if not link or ":" in link:
            continue
        target = (path.parent / link).resolve().relative_to(root).as_posix()
        if target not in paths and not any(p.startswith(target+"/") for p in paths):
            errors.append(f"{name} links to missing file {target}")
if errors:
    raise SystemExit("\n".join(errors))
print(f"Checked {len(paths)} files for FlashTDA {version}")
