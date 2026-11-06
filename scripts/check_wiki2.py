import urllib.request
from web_content import PageContentParser, _is_boilerplate, _MAIN_TAGS, _BOILERPLATE_HINTS
import re

url = 'https://en.wikipedia.org/wiki/2015_NBA_Finals'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req, timeout=10) as response:
    body = response.read(200000).decode('utf-8', errors='replace')

# Check what tags/attributes are around the main content
# Find the main tag and surrounding content
main_start = body.find('<main id="content"')
if main_start >= 0:
    snippet = body[main_start:main_start+5000]
    print('MAIN TAG AREA:')
    print(snippet[:2000])
    print('---')

# Check what tags are inside main
main_end = body.find('</main>', main_start)
if main_end >= 0:
    main_content = body[main_start:main_end]
    # Find all tags
    tags = re.findall(r'<(\w+)[^>]*>', main_content)
    tag_counts = {}
    for tag in tags:
        tag_counts[tag] = tag_counts.get(tag, 0) + 1
    print('Tags inside main:', sorted(tag_counts.items(), key=lambda x: -x[1])[:30])