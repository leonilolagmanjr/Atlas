import urllib.request
from web_content import PageContentParser, _is_boilerplate, _VOID_TAGS
import re

url = 'https://en.wikipedia.org/wiki/2015_NBA_Finals'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req, timeout=10) as response:
    body = response.read(200000).decode('utf-8', errors='replace')

# Test _is_boilerplate on the html tag
# First, let's parse the first few tags manually to see attributes
from html.parser import HTMLParser

class DebugParser(HTMLParser):
    def handle_starttag(self, tag, attrs):
        attrs_dict = {k.lower(): v for k, v in attrs}
        boilerplate = _is_boilerplate(tag, attrs_dict)
        void = tag in _VOID_TAGS
        print(f'TAG: {tag} void={void} boilerplate={boilerplate} attrs={attrs_dict}')
        if tag == 'head':
            print('  -> HEAD TAG FOUND')
            # Stop after head
            raise StopIteration

try:
    parser = DebugParser()
    parser.feed(body[:5000])
except StopIteration:
    pass