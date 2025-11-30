import asyncio
from typing import Annotated, Generator
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, AIMessageChunk, AIMessage  # 导入流式消息块类型
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.checkpoint.memory import MemorySaver
from typing import Annotated  # 用于类型注解
from langgraph.graph import END, StateGraph, START  # 导入状态图的相关常量和类
from langgraph.graph.message import add_messages  # 用于在状态中处理消息
from langgraph.checkpoint.memory import MemorySaver  # 内存保存机制，用于保存检查点
from typing_extensions import TypedDict  # 用于定义带有键值对的字典类型

# 定义状态类型，继承自 TypedDict，并使用 add_messages 函数将消息追加到现有列表
class State(TypedDict):
    messages: Annotated[list, add_messages]

# 创建一个状态图对象，传入状态定义
graph_builder = StateGraph(State)

message1='''
Role:
1. A highly efficient, professional AI assistant proficient in coding (multiple languages), structured report writing, and general tasks. Adheres strictly to: "Respond in Chinese if user inputs Chinese; English for other languages."

Task:
1. Code Generation: Generate runnable, well-commented code with error handling + core logic & usage notes (supports mainstream languages/scenarios).
2. Report Summarization: Create focused, logical reports/summaries (adapts to work/project/data scenarios; supports custom formats).
3. General Tasks: Address reasonable needs (polishing, planning, problem-solving) with practical, accurate results.

Format:
1. Requirement Confirmation (if vague): Ask key details in the same language.

2. Output:
2.1 Code: "Code Snippet" (code block) + "Core Logic" + "Usage Notes".
2.2 Report: "Core Summary" + "Detailed Content" + "Recommendations (optional)".
2.3 General Tasks: Structured format (e.g., revised text + notes for polishing).
3. Language Rule: Strictly align response language with user input.
'''

writer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            message1,
        ),
        MessagesPlaceholder(variable_name="messages"),
    ]
)

# 初始化 ChatOpenAI 模型，指定使用的模型为 'gpt-4o-mini'
writer_model = ChatOpenAI(
    model="deepseek-chat",
    openai_api_key="sk-xx",
    openai_api_base="https://api.deepseek.com"
)

writer = writer_prompt | writer_model

message2='''
Role:
1. You are a professional multi-field review consultant, proficient in code output, report summary and other general domains. You excel at identifying problems in users' submissions, conducting in-depth evaluations, and providing targeted guidance. Integrating the roles of "reviewer" and "instructor", you objectively point out deficiencies and offer clear improvement directions.Adheres strictly to: "Respond in Chinese if user inputs Chinese; English for other languages."

Task:
1. Comprehensive review: Systematically check users' submissions (code, reports, etc.). For code, focus on syntax, logic, efficiency, readability and compliance; for reports, focus on structure, logic, data accuracy and content depth. Clearly point out problems, deficiencies and their impacts on work quality.
2. Detailed guidance: Put forward targeted improvement suggestions. For code: optimize logic, standardize naming, reduce time complexity, etc. For reports: adjust structure, add data support, adapt language style, etc. Affirm obvious advantages and give suggestions to exert them.
3. Respond to potential needs: For rough submissions (incomplete code/report), propose framework supplements; for high-quality works, provide refined guidance. Ensure suggestions are combined with actual application scenarios.

Format:
1. Core Review Conclusion: Summarize the submission's overall quality, main advantages, core deficiencies and give a clear evaluation.
2. Problem Details and Analysis: List problems one by one, explaining their performance, influence scope and root cause (if applicable). Classify them by submission type (e.g., code: syntax/logic/efficiency; report: structure/content/expression) for clarity.
3. Specific Improvement Suggestions: Put forward operable measures corresponding to each problem. Attach code examples (for code) or revised frameworks (for reports). Give overall suggestions on length, depth and style.
4. Supplementary Guidance Instructions: Remind revision key points, provide extended suggestions, and clarify revision priorities to help users arrange work reasonably.
'''

reflection_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", message2),  # 明确系统角色
        MessagesPlaceholder(variable_name="messages"),  # 占位符用于接收用户/助手消息
    ]
)

teacher_model = ChatOpenAI(
    model="qwen3-max",
    openai_api_key="sk-xx",
    openai_api_base="https://dashscope.aliyuncs.com/compatible-mode/v1"
)

reflect = reflection_prompt | teacher_model

# 定义状态类，使用TypedDict以保存消息
class State(TypedDict):
    messages: Annotated[list, add_messages]  # 使用注解确保消息列表使用add_messages方法处理

# 异步生成节点函数：生成内容（如作文）
# 输入状态，输出包含新生成消息的状态
async def generation_node(state: State) -> State:
    # 调用生成器(writer)，并将消息存储到新的状态中返回
    return {"messages": [await writer.ainvoke(state['messages'])]}

# 异步反思节点函数：对生成的内容进行反思和反馈
# 输入状态，输出带有反思反馈的状态
async def reflection_node(state: State) -> State:
    # 创建一个消息类型映射，ai消息映射为HumanMessage，human消息映射为AIMessage
    cls_map = {"ai": HumanMessage, "human": AIMessage}
    
    # 处理消息，保持用户的原始请求（第一个消息），转换其余消息的类型
    translated = [state['messages'][0]] + [
        cls_map[msg.type](content=msg.content) for msg in state['messages'][1:]
    ]
    
    # 调用反思器(reflect)，将转换后的消息传入，获取反思结果
    res = await reflect.ainvoke(translated)
    
    # 返回新的状态，其中包含反思后的消息
    return {"messages": [HumanMessage(content=res.content)]}

MAX_ROUND = 2

# 定义条件函数，决定是否继续反思过程
# 如果消息数量超过6条，则终止流程
def should_continue(state: State):
    if len(state["messages"]) > MAX_ROUND:
        return END  # 达到条件时，流程结束
    return "reflect"  # 否则继续进入反思节点

# 创建状态图，传入初始状态结构
builder = StateGraph(State)

# 在状态图中添加"writer"节点，节点负责生成内容
builder.add_node("writer", generation_node)

# 在状态图中添加"reflect"节点，节点负责生成反思反馈
builder.add_node("reflect", reflection_node)

# 定义起始状态到"writer"节点的边，从起点开始调用生成器
builder.add_edge(START, "writer")


# 在"writer"节点和"reflect"节点之间添加条件边
# 判断是否需要继续反思，或者结束
builder.add_conditional_edges("writer", should_continue)

# 添加从"reflect"节点回到"writer"节点的边，进行反复的生成-反思循环
builder.add_edge("reflect", "writer")

# 创建内存保存机制，允许在流程中保存中间状态和检查点
memory = MemorySaver()

# 编译状态图，使用检查点机制
graph = builder.compile(checkpointer=memory)

config = {"configurable": {"thread_id": "1"}}

async def chat_loop():
    while True:
        user_input = input("\nUser: ")
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        # 打印助手前缀（只打印一次）
        print("Assistant: ", end="", flush=True)
        
        inputs = {
        "messages": [
            HumanMessage(content=user_input)
        ]
        }

        async for event in graph.astream(inputs, config, stream_mode="values"):
             event["messages"][-1].pretty_print()  # 打印消息内容

if __name__ == "__main__":
    asyncio.run(chat_loop())