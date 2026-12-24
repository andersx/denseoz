#!/usr/bin/env bash
# Runs the C++ test program, one process per routine:   ./run_tests.sh [quick]
# BUILD = build directory (default build), JOBS = parallel processes (default 4; each needs 1-3 GB)
cd "$(dirname "$0")/${BUILD:-build}" || exit 1
export MODE=${1:-full}
printf '%s\n' symm syr2k trmm potrf potrs trtri potri | xargs -P "${JOBS:-4}" -I{} sh -c './test_denseoz {} $MODE > test_{}.log 2>&1; rc=$?; grep FAIL: test_{}.log | head -5; tail -2 test_{}.log | head -1; exit $rc'
rc=$?
./test_denseoz api "$MODE" || rc=1   # on its own: it measures and fills up GPU memory
[ $rc = 0 ] && echo "ALL PASSED" || echo "SOME TESTS FAILED"
exit $rc
