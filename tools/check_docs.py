"""Run the Python code blocks of a Markdown guide in order and compare their printed output with the output block
that follows each of them.

    PYTHONPATH=src python3 -B -u tools/check_docs.py docs/GETTING_STARTED.md [--show]

Rules: every ```python block runs in one shared namespace, in a temporary working directory. A block directly followed
by a plain ``` block must print exactly that text (trailing spaces ignored). Blocks containing "/path/to" or
"Code(HX, HZ" are placeholders and are skipped. --show prints each block's output instead of failing on differences.
Exit code 1 if any output differs.
"""
import contextlib
import io
import os
import re
import sys
import tempfile
import time

SKIP = ("/path/to", "Code(HX, HZ")
FENCE = re.compile(r"```(\w*)\n(.*?)```", re.S)


def blocks(text):
    """list of (code, expected or None)"""
    out = []
    ms = list(FENCE.finditer(text))
    for i, m in enumerate(ms):
        if m.group(1) != "python":
            continue
        exp = None
        if i + 1 < len(ms) and ms[i + 1].group(1) == "" and not text[m.end():ms[i + 1].start()].strip():
            exp = ms[i + 1].group(2)
        out.append((m.group(2), exp))
    return out


def norm(s):
    return "\n".join(line.rstrip() for line in s.strip().splitlines())


def main(argv):
    path, show = argv[0], "--show" in argv
    text = open(path).read()
    ns = {"__name__": "__docs__"}
    bad = 0
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            for k, (code, exp) in enumerate(blocks(text), 1):
                if any(s in code for s in SKIP):
                    print("block %d: skipped (placeholder)" % k)
                    continue
                buf = io.StringIO()
                t0 = time.process_time()
                with contextlib.redirect_stdout(buf):
                    exec(compile(code, "%s block %d" % (path, k), "exec"), ns)
                got = buf.getvalue()
                dt = time.process_time() - t0
                if show or exp is None:
                    print("block %d (%.1f CPU s):\n%s" % (k, dt, got.rstrip()))
                elif norm(got) != norm(exp):
                    bad += 1
                    print("block %d DIFFERS (%.1f CPU s)\n--- expected\n%s\n--- got\n%s" % (k, dt, norm(exp), norm(got)))
                else:
                    print("block %d: output matches (%.1f CPU s)" % (k, dt))
        finally:
            os.chdir(cwd)
    print("%d block(s) differ" % bad)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
