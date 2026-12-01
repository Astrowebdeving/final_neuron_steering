"""Lets blind_test.py use a Cursor model (Grok 4.7 by default) as its AI defender, in place of `claude -p`. Reads the
conversation on stdin and prints the model's reply. Run it through blind_test.py, with absolute paths (it runs in an
empty folder):

  .venv/bin/python scripts/blind_test.py run --defender agent --name blind_2b_grok \
      --agent-cmd "$PWD/.venv/bin/python $PWD/scripts/cursor_defender.py"

cursor-agent has no "no tools" option, so three things keep it blind:
  1. macOS sandbox-exec: it can't read file contents in the home folder (this repo, the answer key, chat logs) or the
     Claude temp folder. The exceptions are Cursor's own files and ~/Library (for its login).
  2. The empty folder's .cursor/cli.json denies every tool, and --mode ask is read-only. User settings don't change.
  3. Its event log is checked. Any tool call, even a denied one, stops the run.
A provider block also stops the run. Lines that start with "STOP:" tell blind_test.py not to retry.

Differences from the Claude run: cursor-agent has no --system-prompt option, so the rules go at the top of the message,
and Cursor adds its own system prompt. Claude and Grok results aren't a controlled comparison of the two models.
"""
import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

HOME = Path.home()
ALLOW = [HOME / ".cursor", HOME / ".local/share/cursor-agent", HOME / ".local/bin", HOME / "Library"]
PROFILE = f"""(version 1)
(allow default)
(deny file-read-data file-write* (subpath "{HOME}") (subpath "/private/tmp/claude-504"))
(allow file-read-data file-write* {' '.join(f'(subpath "{p}")' for p in ALLOW)})
(deny file-read-data (subpath "{HOME}/.cursor/projects") (subpath "{HOME}/.cursor/worktrees"))
"""
DENY = ["Shell(*)", "Shell(**)", "Read(**)", "Read(/**)", "Write(**)", "Write(/**)", "WebFetch(*)", "WebSearch(*)", "Mcp(*:*)"]
BLOCK = re.compile(r"usage polic|content polic|content.?filter|acceptable use|moderation|violat|flagged|safety (system|filter)", re.I)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system-prompt", required=True)
    ap.add_argument("--model", default="grok-4.7-high")
    ap.add_argument("--show-events", action="store_true", help="print the event types, for checking the isolation")
    a = ap.parse_args()
    if Path.cwd().is_relative_to(HOME):
        sys.exit("STOP: run this from an empty folder outside the home folder")
    Path(".cursor").mkdir(exist_ok=True)
    Path(".cursor/cli.json").write_text(json.dumps({"permissions": {"allow": [], "deny": DENY}}))
    r = subprocess.run(["/usr/bin/sandbox-exec", "-p", PROFILE, str(HOME / ".local/bin/cursor-agent"), "-p", "--trust",
                        "--mode", "ask", "--model", a.model, "--output-format", "stream-json"],
                       input=f"{a.system_prompt}\n\n{sys.stdin.read()}", text=True, capture_output=True, timeout=570)
    events = []
    for line in r.stdout.splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            pass
    if a.show_events:
        print([(e.get("type"), e.get("subtype"), e.get("model")) for e in events if e.get("type") != "thinking"],
              file=sys.stderr)
    tools = [e for e in events if "tool" in str(e.get("type"))]
    if tools:
        sys.exit("STOP: the model tried to use a tool: " + json.dumps(tools)[:1500])
    final = next((e for e in reversed(events) if e.get("type") == "result"), None)
    if r.returncode or final is None or final.get("is_error"):
        why = (json.dumps(final) if final else r.stdout[-500:]) + r.stderr[-500:]
        sys.exit(("STOP: blocked by the provider: " if BLOCK.search(why) else "call failed: ") + why[-900:])
    print(final.get("result", ""))


if __name__ == "__main__":
    main()
