"""Vendor the selected public beUI registry sources, recording hashes and license."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
NAMES = 'animated-sidebar combobox select multi-select collapsible sortable-stack table pagination tabs button-base switch input tooltip popover morphing-modal drawer animated-toast-stack alert message message-scroller prompt-input approval-card timeline funnel-chart sparkline status-bar card animated-badge loader'.split()

def fetch(url):
    return subprocess.check_output(['curl', '-fsSL', '--retry', '2', '--max-time', '40', url])

def download(name):
    url = f'https://beui.dev/r/{name}.json'
    raw = fetch(url)
    return name, url, raw, json.loads(raw)

def main():
    previous = json.loads((ROOT / 'BEUI-SOURCES.json').read_text()) if sys.argv[1:] and (ROOT / 'BEUI-SOURCES.json').exists() else {}
    names = sys.argv[1:] or NAMES
    entries = [e for e in previous.get('components', []) if e['name'] not in names]
    deps = set(previous.get('dependencies', []))
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for name, url, raw, obj in pool.map(download, names):
            files = []
            for f in obj.get('files', []):
                path = ROOT / 'src' / f['path']
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(f['content'])
                files.append(f['path'])
            deps.update(obj.get('dependencies', []))
            entries.append({'name': name, 'url': url, 'sha256': hashlib.sha256(raw).hexdigest(), 'files': files, 'registryDependencies': obj.get('registryDependencies', [])})
    (ROOT / 'BEUI-SOURCES.json').write_text(json.dumps({'retrieved': '2026-11-12', 'components': entries, 'dependencies': sorted(deps)}, ensure_ascii=False, indent=2) + '\n')
    (ROOT / 'BEUI-LICENSE').write_bytes(fetch('https://raw.githubusercontent.com/starc007/ui-components/main/LICENSE'))
    print(json.dumps({'components': len(entries), 'files': sum(len(e['files']) for e in entries), 'dependencies': sorted(deps), 'registryDependencies': sorted({d for e in entries for d in e['registryDependencies']})}))

if __name__ == '__main__':
    main()
