import requests
import json
import time

# ---------- 你的智能体配置 ----------
BASE_URL = "http://10.242.108.168:32300/api/proxy/api/v1"
APP_ID = "d7krukulvnddsophblh0"
API_KEY = "d7ksc7mlvnddsophbm5g"

# ---------- 用户标识 ----------
USER_ID = "321"
QUESTION = "讲解一下中信登录系统的整个流程"


class HiAgentSimpleClient:
    """封装非流式纯文本查询的客户端"""

    def __init__(self, base_url: str, api_key: str):
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.headers = {
            'Apikey': self.api_key,
            'Content-Type': 'application/json'
        }

    def create_conversation(self, user_id: str) -> str:
        """创建新会话，返回 AppConversationID"""
        url = f"{self.base_url}/create_conversation"
        data = {"UserID": user_id}
        resp = requests.post(url, headers=self.headers, json=data)
        resp.raise_for_status()
        # 根据 aa.py 中的返回结构提取
        return resp.json()["Conversation"]["AppConversationID"]

    def chat_blocking(self, conversation_id: str, user_id: str, query: str) -> dict:
        """
        非流式发送纯文本问题，返回完整响应 JSON
        """
        url = f"{self.base_url}/chat_query_v2"

        # 构建纯文本 Multimodal 结构
        multimodal_content = [{"type": "text", "text": query}]

        payload = {
            "AppConversationID": conversation_id,
            "UserID": user_id,
            "Query": query,
            "ResponseMode": "blocking",
            "Multimodal": multimodal_content
        }

        resp = requests.post(url, headers=self.headers, json=payload, timeout=60)
        resp.raise_for_status()
        return resp.json()

    @staticmethod
    def extract_answer(response_json: dict) -> str:
        """
        从阻塞式响应中提取回答文本。
        根据实际返回结构调整，常见路径：
          - response["answer"]
          - response["Data"]["answer"]
        """
        # 尝试直接获取顶层 answer
        if "answer" in response_json:
            return response_json["answer"]
        # 尝试嵌套结构
        if "Data" in response_json and isinstance(response_json["Data"], dict):
            return response_json["Data"].get("answer", "")
        # 如果都没有，返回完整 JSON 字符串供调试
        return json.dumps(response_json, ensure_ascii=False)


def main():
    client = HiAgentSimpleClient(BASE_URL, API_KEY)

    try:
        # 1. 创建对话
        print("正在创建对话...")
        conversation_id = client.create_conversation(USER_ID)
        print(f"✅ 对话创建成功，ID: {conversation_id}")

        # 2. 发起非流式提问
        print(f"\n正在提问：{QUESTION}")
        start_time = time.time()
        response = client.chat_blocking(conversation_id, USER_ID, QUESTION)

        # 3. 提取并打印答案
        answer = client.extract_answer(response)
        print("\n" + "=" * 50)
        print("【回答内容】")
        print(answer)
        print("=" * 50)
        print(f"\n⏱️ 整体耗时：{time.time() - start_time:.2f} 秒")

        #打印完整响应供调试
        print("\n[完整响应]")
        print(json.dumps(response, indent=2, ensure_ascii=False))

    except requests.exceptions.HTTPError as e:
        print(f"❌ HTTP 错误：{e}")
        if e.response is not None:
            print(f"响应内容：{e.response.text}")
    except KeyError as e:
        print(f"❌ 解析响应字段失败，缺少键：{e}")
        print("可能 API 返回结构与预期不符，请检查完整响应。")
    except Exception as e:
        print(f"❌ 未知错误：{e}")


if __name__ == "__main__":
    main()