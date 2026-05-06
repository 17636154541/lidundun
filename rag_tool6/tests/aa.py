import hashlib
import requests
import json
import re
from pathlib import Path
from typing import Optional, Dict, Any, List


class HiAgentChatClient:
    """
    HiAgent v2.4.0 对话客户端
    支持：创建会话 → 上传文件（bb.py方式） → 流式对话（ChatQueryV2）
    """

    def __init__(self, base_url: str, api_key: str):
        self.base_url = base_url.rstrip('/')
        self.api_key = api_key
        self.upload_proxy = self.base_url.rsplit('/api/v1', 1)[0]

    # ---------- 1. 创建会话 ----------
    def create_conversation(self, user_id: str, inputs: Optional[Dict] = None) -> str:
        url = f"{self.base_url}/create_conversation"
        headers = {
            "Apikey": self.api_key,
            "Content-Type": "application/json"
        }
        payload = {
            "UserID": user_id,
            "Inputs": inputs or {}
        }

        print("[会话] 正在创建...")
        resp = requests.post(url, headers=headers, json=payload, timeout=30)
        if resp.status_code != 200:
            print(f"[会话] 失败: HTTP {resp.status_code}\n响应: {resp.text}")
            resp.raise_for_status()

        data = resp.json()
        conv_id = data.get("Conversation", {}).get("AppConversationID")
        if not conv_id:
            raise ValueError(f"响应中缺少 AppConversationID: {data}")

        print(f"[会话] 创建成功，ID = {conv_id}")
        return conv_id

    # ---------- 2. 文件上传（file_upload.py 方式） ----------
    @staticmethod
    def calculate_sha256(file_path: str) -> str:
        sha = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                sha.update(chunk)
        return sha.hexdigest()

    def upload_file(self, file_path: str) -> Optional[Dict[str, Any]]:
        try:
            file_path_obj = Path(file_path)
            if not file_path_obj.exists():
                print(f"[上传] 文件不存在: {file_path}")
                return None

            sha256 = self.calculate_sha256(file_path)
            file_size = file_path_obj.stat().st_size
            file_name = file_path_obj.name

            ext = file_path_obj.suffix.lower()
            content_type = {
                '.pdf': 'application/pdf',
                '.png': 'image/png',
                '.jpg': 'image/jpeg',
                '.jpeg': 'image/jpeg',
                '.txt': 'text/plain'
            }.get(ext, 'application/octet-stream')

            upload_url = (
                f"{self.upload_proxy}/up?"
                f"Action=UploadRaw&Version=2022-01-01&Region=cn-north-1&Id={sha256}&Expire=2h"
            )
            headers = {
                "X-Content-Sha256": sha256,
                "Content-Type": content_type,
                "Content-Length": str(file_size)
            }

            print(f"[上传] 开始上传 {file_name} ({file_size} bytes)")
            with open(file_path, "rb") as f:
                file_bytes = f.read()

            resp = requests.post(upload_url, headers=headers, data=file_bytes, timeout=60)
            resp.raise_for_status()

            result = resp.json()
            path = result.get("Result", {}).get("Path")
            if not path:
                print(f"[上传] 响应缺少 Path: {result}")
                return None

            download_url = (
                f"{self.upload_proxy}/down?"
                f"Action=Download&Version=2022-01-01&Path={path}&IsAnonymous=true"
            )

            file_info = {
                "Name": file_name,
                "Path": path,
                "Size": file_size,
                "Url": download_url
            }
            print(f"[上传] 成功，下载链接: {download_url}")
            return file_info

        except Exception as e:
            print(f"[上传] 失败: {e}")
            return None

    # ---------- 3. 对话 V2（流式，修复 JSON 解析和乱码） ----------
    def chat_v2_stream(
        self,
        user_id: str,
        conversation_id: str,
        query: str,
        files: Optional[List[Dict]] = None
    ) -> str:
        url = f"{self.base_url}/chat_query_v2"
        headers = {
            "Apikey": self.api_key,
            "Content-Type": "application/json",
            "Accept": "text/event-stream"
        }
        payload = {
            "UserID": user_id,
            "AppConversationID": conversation_id,
            "Query": query,
            "ResponseMode": "streaming"
        }
        if files:
            payload["QueryExtends"] = {"Files": files}

        print("\n[对话] 发送请求...")
        resp = requests.post(url, headers=headers, json=payload, stream=True, timeout=120)
        resp.raise_for_status()

        full_answer_raw = ""
        print("\n" + "-" * 50 + "\n[模型回复]")

        for line in resp.iter_lines(decode_unicode=True):
            if not line:
                continue
            if line.startswith("data:"):
                data_str = line[5:].strip()
                if not data_str:
                    continue

                # ---- 修复 JSON 解析 ----
                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    # 如果直接解析失败，尝试用正则提取有效 JSON 部分
                    match = re.search(r'\{.*\}', data_str, re.DOTALL)
                    if match:
                        try:
                            event = json.loads(match.group())
                        except:
                            print(f"[警告] 无法解析: {data_str[:80]}...")
                            continue
                    else:
                        print(f"[警告] 无法解析: {data_str[:80]}...")
                        continue

                etype = event.get("event")
                if etype == "message":
                    answer_chunk = event.get("answer", "")
                    full_answer_raw += answer_chunk

                    # ---- 处理内嵌 JSON 和中文乱码 ----
                    # 尝试将 answer 解析为 JSON 对象
                    try:
                        # 第一次解析：将字符串转为 dict
                        answer_obj = json.loads(answer_chunk)
                    except (json.JSONDecodeError, TypeError):
                        # 不是 JSON，直接输出（可能是普通文本）
                        print(answer_chunk, end="", flush=True)
                        continue

                    # 如果 answer_obj 有 output 字段，且是字符串，再解析一层
                    if "output" in answer_obj and isinstance(answer_obj["output"], str):
                        try:
                            inner_obj = json.loads(answer_obj["output"])
                            # 输出格式化的 JSON（人类可读）
                            print(json.dumps(inner_obj, indent=2, ensure_ascii=False))
                        except (json.JSONDecodeError, TypeError):
                            # output 不是 JSON，直接打印字符串
                            print(answer_obj["output"])
                    else:
                        # 直接输出整个 answer_obj
                        print(json.dumps(answer_obj, indent=2, ensure_ascii=False))

                elif etype == "message_end":
                    print("\n" + "-" * 50)
                    print(f"[对话] 结束，TaskID = {event.get('task_id')}")
                    break

        # 如果未在流中打印完整结构，最后再尝试解析一次全量数据
        if full_answer_raw:
            try:
                final_obj = json.loads(full_answer_raw)
                if "output" in final_obj and isinstance(final_obj["output"], str):
                    inner = json.loads(final_obj["output"])
                    print("\n[最终结构化数据]")
                    print(json.dumps(inner, indent=2, ensure_ascii=False))
            except:
                pass

        return full_answer_raw

    # ---------- 4. 一键完整流程 ----------
    def run_with_file(
        self,
        user_id: str,
        file_path: str,
        question: str,
        inputs: Optional[Dict] = None
    ):
        file_info = self.upload_file(file_path)
        if not file_info:
            print("❌ 文件上传失败，终止流程。")
            return

        try:
            conv_id = self.create_conversation(user_id, inputs)
        except Exception as e:
            print(f"❌ 创建会话失败: {e}")
            return

        try:
            self.chat_v2_stream(user_id, conv_id, question, files=[file_info])
        except Exception as e:
            print(f"❌ 对话失败: {e}")


# ================= 使用示例 =================
if __name__ == "__main__":
    BASE_URL = "http://10.242.108.168:32300/api/proxy/api/v1"
    API_KEY = "d7jk6c6lvnd44mqja5tg"          # 请替换为实际 ApiKey
    USER_ID = "invoice_user_001"
    TEST_FILE = r"D:\WORK_temporary_file\境外样例票据\交通\日本\微信图片_202505161638442.jpg"
    QUESTION = "请识别这张票据的结构化信息"

    client = HiAgentChatClient(BASE_URL, API_KEY)
    client.run_with_file(USER_ID, TEST_FILE, QUESTION)