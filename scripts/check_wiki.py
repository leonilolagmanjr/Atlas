import urllib.request
import re

url = 'https://en.wikipedia.org/wiki/2015_NBA_Finals'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req, timeout=10) as response:
    body = response.read(50000).decode('utf-8', errors='replace')

# Look for main content div
patterns = [
    r'<main[^>]*>',
    r'<article[^>]*>',
    r'id="mw-content-text"',
    r'class="mw-content-text"',
    r'role="main"',
    r'role="article"',
]

for pattern in patterns:
    matches = list(re.finditer(pattern, body, re.IGNORECASE))
    if matches:
        print('Found ' + pattern + ': ' + str(len(matches)) + ' matches')
        for m in matches[:3]:
            print('  at ' + str(m.start()) + ': ...' + body[max(0,m.start()-50):m.start()+100] + '...')
    else:
        print('Not found: ' + pattern)