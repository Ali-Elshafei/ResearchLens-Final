"""Run browser checks with an isolated localhost server and stop it on exit."""
import os
import subprocess
import sys
import time
from urllib.request import urlopen
from src.config import ROOT


def main():
    port = '8517'
    os.environ['RESEARCHLENS_URL'] = 'http://127.0.0.1:' + port
    command = [sys.executable, '-m']
    server = subprocess.Popen(command + ['scripts.serve', '--port', port], cwd=ROOT)
    try:
        for _ in range(60):
            if server.poll() is not None:
                raise RuntimeError('Streamlit failed to start')
            try:
                with urlopen(os.environ['RESEARCHLENS_URL']+'/_stcore/health',timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(1)
        else:
            raise TimeoutError('Streamlit health check')
        for module in sys.argv[1:] or ['scripts.check_web','scripts.check_live','demo.record_demo']:
            if module not in ('scripts.check_web','scripts.check_live','demo.record_demo'):
                raise ValueError(module)
            subprocess.run(command+[module]+(['--condensed'] if module=='demo.record_demo' else []),check=True)
    finally:
        server.terminate()
        server.wait()


if __name__ == '__main__':
    main()
