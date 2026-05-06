import hashlib
import requests


# 计算文件SHA256（复用性更强的独立函数）
def calculate_sha256(file_path):
    # 创建SHA-256哈希对象
    sha256_hash = hashlib.sha256()
    # 逐块读取大文件（避免内存溢出）
    with open(file_path, "rb") as f:
        for byte_block in iter(lambda: f.read(4096), b""):
            sha256_hash.update(byte_block)
    # 返回十六进制哈希值
    return sha256_hash.hexdigest()


# 发送上传请求并返回下载链接
def send_request(file_path):
    try:
        # 1. 计算文件SHA256（调用上面的函数，避免重复逻辑）
        sha256_hash = calculate_sha256(file_path)
        print(f"文件 {file_path} 的 SHA-256 哈希值是: {sha256_hash}")

        # 2. 读取文件二进制内容
        with open(file_path, "rb") as f:
            file_bytes = f.read()

        # 3. 构造请求头
        headers = {
            "X-Content-Sha256": sha256_hash,
            "Content-Type": "application/pdf",  # 通用二进制类型，适配图片/文件
            "Content-Length": str(len(file_bytes))
        }

        # 4. 构造上传URL（替换{}为实际的ID，若ID固定可直接写死）
        upload_url = (
            "http://10.242.108.168:32300/api/proxy/up?"
            "Action=UploadRaw&Version=2022-01-01&Region=cn-north-1&Id={}&Expire=2h"
        ).format(sha256_hash)  # 这里Id用了sha256，若有固定ID需替换

        # 5. 发送POST请求（添加超时，避免卡死）
        response = requests.post(
            upload_url,
            headers=headers,
            data=file_bytes,
            timeout=60  # 超时时间60秒
        )
        response.raise_for_status()  # 触发HTTP错误（如4xx/5xx）

        # 6. 解析响应（增加容错，避免JSON解析失败）
        print(f"响应内容: {response.text}")
        upload_response = response.json()

        # 7. 获取Path并拼接下载链接（增加空值判断）
        if "Result" in upload_response and "Path" in upload_response["Result"]:
            path = upload_response["Result"]["Path"]
            download_url = (
                "http://10.242.108.168:32300/api/proxy/down?"
                "Action=Download&Version=2022-01-01&Path={}&IsAnonymous=true"
            ).format(path)
            print(f"下载链接: {download_url}")
            return download_url
        else:
            print("响应中未找到Result/Path字段")
            return None

    except FileNotFoundError:
        print(f"错误：文件 {file_path} 不存在")
        return None
    except requests.exceptions.RequestException as e:
        print(f"请求失败：{str(e)}")
        return None
    except ValueError:
        print(f"响应不是合法的JSON格式：{response.text}")
        return None
    except Exception as e:
        print(f"未知错误：{str(e)}")
        return None


# 示例用法
if __name__ == "__main__":
    # 替换为你的文件路径（支持带空格的路径）
    file_path = r"D:\WORK_temporary_file\境外样例票据\交通\白俄罗斯\李伟7.12-7.14.pdf"
    # 调用函数并接收下载链接
    download_url = send_request(file_path)
    # 可选：打印最终下载链接
    if download_url:
        print(f"最终下载地址：{download_url}")