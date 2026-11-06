import sys
sys.path.insert(0, '.')
from tools import ExecutionMode, PermissionEngine, ToolRegistry, ToolRouter
from computer.runtime import register_read_only_tools
from config import COMPUTER_ROOT

registry = ToolRegistry()
from computer.runtime import register_read_only_tools
register_read_only_tools(registry, root=COMPUTER_ROOT, ask=None)
router = ToolRouter(registry=registry, permission_engine=PermissionEngine(mode=ExecutionMode.AUTONOMOUS))

result = router.execute('web.search', {'query': 'NBA Finals 2015 winner', 'max_results': 6})
print('SEARCH RESULT:')
if result.output and 'results' in result.output:
    for i, r in enumerate(result.output['results']):
        print('  ' + str(i) + ': ' + r['title'] + ' - ' + r['url'])