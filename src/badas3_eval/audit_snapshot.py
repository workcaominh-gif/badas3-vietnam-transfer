"""Box-side audit of the HF snapshot of empiricearth/badas-3.0 against the GitHub clone, before anything is loaded.
  python audit_snapshot.py --snapshot ./work/models/badas3 --repo ./work/badas3
Reports (1) every .py in the snapshot (trust_remote_code would run these) and whether it is byte-identical to the clone's badas3/<same name>,
(2) any line in those files matching a network / process / dynamic-code / write pattern, (3) pickle-bearing files (.bin .pt .pth .pkl .ckpt).
Reads files only. Our eval never uses trust_remote_code: it imports the clone."""
import argparse, hashlib, re
from pathlib import Path
PAT = re.compile(r"subprocess|os\.system|os\.popen|(?<![.\w])eval\(|(?<![.\w])exec\(|__import__|urllib|requests\.|http[s]?://|socket|urlopen|pickle|torch\.load|"
                 r"wget|curl|telemetry|analytics|posthog|sentry|\.write\(|write_text|write_bytes|open\([^)]*['\"][wa]|shutil|os\.remove|unlink|execve|setenv|environ\[")
a = argparse.ArgumentParser(); a.add_argument("--snapshot", required=True); a.add_argument("--repo", required=True); a = a.parse_args()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
for p in sorted(Path(a.snapshot).rglob("*")):
    if p.suffix in (".bin", ".pt", ".pth", ".pkl", ".ckpt"): print("PICKLE-CAPABLE FILE:", p)
for p in sorted(Path(a.snapshot).rglob("*.py")):
    twin = Path(a.repo) / "badas3" / p.name
    same = "no twin in clone" if not twin.exists() else ("IDENTICAL to clone" if sha(p) == sha(twin) else "DIFFERS from clone")
    print(f"== {p.relative_to(a.snapshot)}  [{same}]")
    for i, l in enumerate(p.read_text(errors="replace").splitlines(), 1):
        if PAT.search(l) and not l.lstrip().startswith("#"): print(f"   {i}: {l.strip()[:150]}")
print("other files:", sorted(x.name for x in Path(a.snapshot).iterdir() if x.suffix != ".py"))
