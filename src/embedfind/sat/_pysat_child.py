"""Child process for the "pysat:<name>" backend: ``python -m embedfind.sat._pysat_child <name> <file.cnf>``.

Runs under RLIMIT_CPU set by the parent (an in-process interrupt does not fire: the C solver holds the GIL).
Output and exit codes follow the SAT-competition convention used by kissat: "v ..." model lines, 10 = SAT, 20 = UNSAT.
"""
import sys


def main() -> int:
    from pysat.formula import CNF
    from pysat.solvers import Solver
    name, path = sys.argv[1], sys.argv[2]
    cnf = CNF(from_file=path)
    with Solver(name=name, bootstrap_with=cnf.clauses) as s:
        if s.solve():
            sys.stdout.write("v " + " ".join(map(str, s.get_model())) + " 0\n")
            sys.stdout.flush()
            return 10
    return 20


if __name__ == "__main__":
    sys.exit(main())
