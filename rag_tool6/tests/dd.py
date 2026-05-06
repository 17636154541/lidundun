import json
import requests

# 阻塞式输出调用方法
def chat_query_v2(user_id: str, app_conversation_id: str, content: str):
    """
    对话类聊天V2
    :param user_id: 用户id
    :param app_conversation_id: 对话id
    :param content: 用户询问的内容
    :return: 接口返回的JSON字典数据
    """
    # 接口地址（简化写法）
    url = "http://10.242.108.168:32300/api/proxy/api/v1/chat_query_v2"

    headers = {
        'Apikey': 'd7jk6c6lvnd44mqja5tg',
        'Content-Type': 'application/json'
    }

    data = {
        "UserID": 123,
        "AppConversationID": "d7kurtelvndf6btfndh0",
        "Query": "你好",
        "ResponseMode": "blocking",
        "QueryExtends": {
            "Files": [
                {
                    "Name": "图片.jpeg",
                    "Path": "upload/full/e2/08/138e3c170afefed8b414f1ad7e76dbb7dab3911a31fcb00240817c4443ff",
                    "Size": 47525,
                    "Url": "http://10.242.108.168:32300/api/proxy/down?Action=Download&Version=2022-01-01&Path=upload/full/e2/08/138e3c170afefed8b414f1ad7e76dbb7dab3911a31fcb00240817c4443ff&IsAnonymous=true"
                }
            ]
        }
    }

    try:
        response = requests.post(url, headers=headers, json=data)
        response.raise_for_status()
        return response.json()

    except requests.exceptions.RequestException as e:
        raise Exception(f"调用chat_query_v2接口失败: {str(e)}")


# ======================================
# 直接运行这里就能调用接口
# ======================================
if __name__ == '__main__':
    result = chat_query_v2("123", "d7kurtelvndf6btfndh0", "你好")
    print("接口返回：")
    print(json.dumps(result, ensure_ascii=False, indent=2))