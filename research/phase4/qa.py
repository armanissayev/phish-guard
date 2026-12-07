"""Run the historical and new engineering suites without fitting or external requests."""
import json
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from frozen import HERE, ROOT
from common import write_json


def main():
    results=[]
    for suite in [HERE.parent/'tests',HERE.parent/'phase3/tests',HERE/'tests']:
        cmd=[sys.executable,'-B','-m','unittest','discover','-s',str(suite.relative_to(ROOT)),'-v']
        result=subprocess.run(cmd,cwd=ROOT,text=True,capture_output=True)
        if result.returncode or 'skipped=' in result.stderr:
            raise RuntimeError(result.stderr)
        # Successful tests can emit a warning between the test name and "ok".
        names=re.findall(r'^(test_\S+) \([^)]+\)',result.stderr,re.M)
        count=int(re.search(r'Ran (\d+) tests?',result.stderr)[1])
        if len(names) != count:
            raise RuntimeError('Incomplete test-case receipt: ' + result.stderr)
        results.append(dict(suite=str(suite.relative_to(ROOT)),passed=count,test_cases=names,failures=0))
    check=subprocess.run([sys.executable,'-B','backend/test_predict.py'],cwd=ROOT,text=True,capture_output=True,check=True)
    if 'Test completed successfully!' not in check.stdout: raise RuntimeError('Backend check did not finish')
    write_json(HERE/'results/tests.json',dict(finished_at=datetime.now(timezone.utc).isoformat(),python=platform.python_version(),
        suites=results,tests_passed=sum(r['passed'] for r in results),backend_prediction='passed',
        evidence_scope='engineering, synthetic fixtures and historical data'))
    print([r['passed'] for r in results], 'plus backend prediction check')
if __name__=='__main__': main()
