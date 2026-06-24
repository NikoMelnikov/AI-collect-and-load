from flask import Flask, render_template, request, jsonify, session
import json
import os
import requests
from langchain_openai import ChatOpenAI
from langchain_community.tools import TavilySearchResults
from langgraph.graph import StateGraph, END, MessagesState
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_community.tools import BaseTool
from pathlib import Path
from dotenv import load_dotenv
from langgraph.prebuilt import ToolNode

# Конфигурация
API_KEY = os.getenv('API_KEY')
BASE_URL = os.getenv('BASE_URL')
MODEL_NAME = os.getenv('MODEL_NAME')
TAVILY_API_KEY = os.getenv('TAVILY_API_KEY')
OAUTH_TOKEN = os.getenv('OAUTH_TOKEN')
ORG_ID = os.getenv('ORG_ID')
TRACKER_BASE_URL = os.getenv('TRACKER_BASE_URL')

headers = {
    "Authorization": f"OAuth {OAUTH_TOKEN}",
    "X-Org-ID": ORG_ID,
    "Content-Type": "application/json"
}

app = Flask(__name__)
app.secret_key = "your-secret-key-change-this"

# Хранилище сессий
sessions = {}


class YandexTrackerCreateTaskTool(BaseTool):
    name: str = "yandex_tracker_create_task"
    description: str = "Создает задачу в Yandex Tracker."

    def _run(
        self,
        summary: str,
        description: str,
        queue: str = "INIT",
        assignee: str = None,
        deadline: str = None
    ) -> str:
        data = {
            "summary": summary,
            "description": description,
            "queue": queue
        }
        if assignee:
            data["assignee"] = assignee
        if deadline:
            data["deadline"] = deadline
        
        response = requests.post(
            f"{TRACKER_BASE_URL}/issues/",
            headers=headers,
            json=data
        )
        
        if response.status_code == 201:
            result = response.json()
            return f"✅ Задача создана: {result.get('key', 'N/A')}"
        else:
            return f"❌ Ошибка: {response.status_code} - {response.text}"


def create_graph():
    search_tool = TavilySearchResults(
        max_results=10,
        tavily_api_key=TAVILY_API_KEY,
        include_answer=True,
        include_raw_content=False
    )
    
    tracker_tool = YandexTrackerCreateTaskTool()
    tools = [search_tool, tracker_tool]
    
    llm = ChatOpenAI(
        api_key=API_KEY,
        base_url=BASE_URL,
        model=MODEL_NAME,
        max_tokens=None
    ).bind_tools(tools)
    
    SYSTEM_PROMPT = '''
Ты - опытный технический менеджер. Клиент обратился с просьбой создать инициативу в Яндекс Трекер.

Поля инициативы:
1. КАКОЙ РЕГУЛЯТОР И ЧТО ТРЕБУЕТ
2. КАКИЕ БИЗНЕС-ПРОЦЕССЫ ЗАТРОНУТЫ
3. ВНЕ СКОУПА ЗАКОНА
4. ПОЧЕМУ ТЕКУЩИЙ БИЗНЕС-ПРОЦЕСС НЕ СООТВЕТСТВУЕТ
5. ПОТЕРЯННЫЙ GMV, ЕСЛИ ИЗБЕЖАТЬ НАРУШЕНИЙ И НИЧЕГО НЕ ДЕЛАТЬ
6. ОБЯЗАТЕЛЬНО: КАКИЕ ПОСЛЕДСТВИЯ И КОГДА ЗА НАРУШЕНИЕ ТРЕБОВАНИЙ

ШАГ 1: Запроси у клиента информацию по всем 6 полям через чат.
ШАГ 2: Найди в интернете через tavily_search_results_json:
- Для поля 1: номер постановления, регулятор, требования, сроки
- Для поля 6: штрафы, санкции, последствия
Ищи в российском сегменте отдельными запросами.
ШАГ 3: Создай задачу в Яндекс Трекер через yandex_tracker_create_task.

ВАЖНО: Сначала собери ВСЕ данные. Только потом создавай задачу.
Отвечай кратко, задавай по 1-2 вопроса за раз.
'''
    
    def should_continue(state: MessagesState):
        messages = state["messages"]
        last_message = messages[-1]
        if last_message.tool_calls:
            return "tools"
        return END
    
    def gather_data(state: MessagesState):
        messages = state["messages"]
        has_system = any(isinstance(m, SystemMessage) for m in messages)
        if not has_system:
            messages.insert(0, SystemMessage(content=SYSTEM_PROMPT))
        
        response = llm.invoke(messages)
        return {"messages": [response]}
    
    tool_node = ToolNode(tools)
    
    workflow = StateGraph(MessagesState)
    workflow.add_node("gather_data_node", gather_data)
    workflow.add_node("tools", tool_node)
    workflow.set_entry_point("gather_data_node")
    workflow.add_conditional_edges("gather_data_node", should_continue, ["tools", END])
    workflow.add_edge("tools", "gather_data_node")
    
    return workflow.compile()


def get_session_graph(session_id):
    if session_id not in sessions:
        sessions[session_id] = {
            "graph": create_graph(),
            "messages": []
        }
    return sessions[session_id]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.json
    message = data.get("message", "")
    session_id = data.get("session_id", "default")
    
    session_data = get_session_graph(session_id)
    session_data["messages"].append({"role": "user", "content": message})
    
    try:
        output = session_data["graph"].invoke({
            "messages": [HumanMessage(content=message)]
        })
        
        last_message = output["messages"][-1]
        response = last_message.content if hasattr(last_message, 'content') else str(last_message)
        
        session_data["messages"].append({"role": "assistant", "content": response})
        
        return jsonify({
            "response": response,
            "session_id": session_id
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/reset", methods=["POST"])
def reset():
    session_id = request.json.get("session_id", "default")
    if session_id in sessions:
        del sessions[session_id]
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
