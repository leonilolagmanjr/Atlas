import urllib.request
from web_content import PageContentParser

url = 'https://en.wikipedia.org/wiki/2015_NBA_Finals'
req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
with urllib.request.urlopen(req, timeout=10) as response:
    body = response.read(200000).decode('utf-8', errors='replace')

# Monkey-patch the parser to add debug output
original_handle_starttag = PageContentParser.handle_starttag
original_handle_endtag = PageContentParser.handle_endtag
original_handle_data = PageContentParser.handle_data

def debug_starttag(self, tag, attrs):
    attributes = {key.lower(): (value or '') for key, value in attrs}
    print(f'START: {tag} depth={self._depth} skip={self._skip_since} main={self._main_since} parts={self._parts is self._main_parts}')
    return original_handle_starttag(self, tag, attrs)

def debug_endtag(self, tag):
    print(f'END: {tag} depth={self._depth} skip={self._skip_since} main={self._main_since}')
    return original_handle_endtag(self, tag)

def debug_data(self, data):
    if data.strip():
        print(f'DATA: "{data[:50]}" depth={self._depth} skip={self._skip_since} main={self._main_since} parts={"main" if self._parts is self._main_parts else "all"}')
    return original_handle_data(self, data)

PageContentParser.handle_starttag = debug_starttag
PageContentParser.handle_endtag = debug_endtag
PageContentParser.handle_data = debug_data

parser = PageContentParser()
# Only feed first 50000 chars to avoid too much output
parser.feed(body[:50000])
print('FINAL _all_parts:', len(parser._all_parts))
print('FINAL _main_parts:', len(parser._main_parts))