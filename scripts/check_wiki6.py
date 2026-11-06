import urllib.request
import re

url = 'https://en.wikipedia.org/wiki/2015_NBA_Finals'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req, timeout=10) as response:
    body = response.read(300000).decode('utf-8', errors='replace')

print('Body length:', len(body))
main_start = body.find('<main id="content"')
print('main_start:', main_start)

# Search for closing main tag in different ways
for search in ['</main>', '<main', '<main ']:
    pos = body.find(search, main_start)
    if pos >= 0:
        print(f'Found "{search}" at {pos}')

# Search for closing main in a wider range
section = body[main_start:main_start+50000]
print('Section length:', len(section))
print('Section end:', section[-500:])

# Look for the content div
if 'mw-parser-output' in body:
    print('Found mw-parser-output in body')
    idx = body.find('mw-parser-output', main_start)
    print('  at:', idx)
    print('  context:', body[idx-100:idx+200])