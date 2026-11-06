import urllib.request
import re

url = 'https://en.wikipedia.org/wiki/2015_NBA_Finals'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req, timeout=10) as response:
    body = response.read(300000).decode('utf-8', errors='replace')

print('Body length:', len(body))
main_start = body.find('<main id="content"')
print('main_start:', main_start)
main_end = body.find('</main>', main_start)
print('main_end:', main_end)
if main_start >= 0 and main_end >= 0:
    main_content = body[main_start:main_end]
    print('main_content length:', len(main_content))
    tags = re.findall(r'<(\w+)[^>]*>', main_content)
    tag_counts = {}
    for tag in tags:
        tag_counts[tag] = tag_counts.get(tag, 0) + 1
    print('Tags inside main:', sorted(tag_counts.items(), key=lambda x: -x[1])[:50])
    
    if 'mw-parser-output' in main_content:
        print('Found mw-parser-output')
    if 'mw-content-text' in main_content:
        print('Found mw-content-text')
    if 'mw-body-content' in main_content:
        print('Found mw-body-content')
else:
    print('Main tag not found properly')