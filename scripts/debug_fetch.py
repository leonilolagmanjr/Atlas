import sys
sys.path.insert(0, '.')
import tempfile
from pathlib import Path
import reasoning.task_interpreter as task_interpreter
import reasoning.recovery as recovery

task_interpreter.ENABLE_LLM_INTERPRETATION = True
recovery.ENABLE_LLM_INTERPRETATION = True

from brain import Brain
from executor import Executor
from memory.context_manager import ContextManager
from memory.conversation_runtime import ConversationRuntime
from memory.memory_manager import MemoryManager
from memory.storage import ConversationStore
from planner import Planner
from tools import ExecutionMode, PermissionEngine, ToolRegistry, ToolRouter
from tools.base import Tool, ToolMetadata, ToolResult
from computer.runtime import register_read_only_tools
from config import COMPUTER_ROOT
from reasoning.reasoning_engine import ReasoningEngine

# Patch the _execute method to see what tools are called
original_execute = ReasoningEngine._execute
def debug_execute(self, name, parameters):
    print('>>> EXECUTE: ' + name + ' params=' + str(parameters))
    result = original_execute(self, name, parameters)
    if name == 'web.fetch':
        # Check if result is a ToolResult or dict
        if hasattr(result, 'output'):
            output = result.output
        elif isinstance(result, dict):
            output = result
        else:
            output = {}
        if output and 'text' in output:
            url = output.get('url', '')[:80]
            text_len = len(output.get('text', ''))
            print('  FETCH RESULT: url=' + url + ' text_len=' + str(text_len))
    return result

ReasoningEngine._execute = debug_execute

from brain import Brain
from executor import Executor
from memory.context_manager import ContextManager
from memory.conversation_runtime import ConversationRuntime
from memory.memory_manager import MemoryManager
from memory.storage import ConversationStore
from planner import Planner
from tools import ExecutionMode, PermissionEngine, ToolRegistry, ToolRouter
from tools.base import Tool, ToolMetadata, ToolResult
from computer.runtime import register_read_only_tools
from config import COMPUTER_ROOT

class _Assistant:
    def __init__(self):
        self._tmp = tempfile.TemporaryDirectory()
        root = Path(self._tmp.name)
        
        registry = ToolRegistry()
        from computer.runtime import register_read_only_tools
        register_read_only_tools(registry, root=COMPUTER_ROOT, ask=None)
        
        router = ToolRouter(registry=registry, permission_engine=PermissionEngine(mode=ExecutionMode.AUTONOMOUS))
        
        from memory.memory_manager import MemoryManager
        class _NullIndex:
            available = False
            def search(self, *_args, **_kwargs): return []
            def index_message(self, **_kwargs): return False
            def forget_conversation(self, *_args, **_kwargs): return None
        
        memory = MemoryManager(ask=None, index=_NullIndex())
        memory._store = ConversationStore(root_folder=root)
        memory._sessions._store = memory._store
        memory._sessions._active_path = root / 'active.json'
        
        brain = Brain(
            vector_store=type('_NoVectorStore', (), {'search': lambda *a, **k: []})(),
            system_prompt='sys',
            retrieval_template='{conversation_history}{context}{question}',
            memory_manager=memory,
            planner=Planner(registry=router, ask=None),
            executor=Executor(vector_store=type('_NoVectorStore', (), {'search': lambda *a, **k: []})(), system_prompt='sys', retrieval_template='{conversation_history}{context}{question}', tool_router=router),
            tool_router=router,
            llm_ask=None,
        )
        self.brain = brain
        self.runtime = ConversationRuntime(memory_manager=memory, brain=brain, context_manager=ContextManager(memory_manager=memory, index=_NullIndex()), ask=None)
        self.conversation_id = self.runtime.start_conversation(title='evidence')
    
    def send(self, message):
        result = self.runtime.handle_message(message, conversation_id=self.conversation_id)
        return result
    
    def close(self):
        self._tmp.cleanup()

assistant = _Assistant()
try:
    result = assistant.send('Who won the NBA Finals in 2015?')
    print('ANSWER:', result.text[:500])
finally:
    assistant.close()