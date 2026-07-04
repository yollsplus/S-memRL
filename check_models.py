import os
import json
import urllib.request
import urllib.error

api_key = os.environ.get("OPENAI_API_KEY", "")
base_url = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")

if not api_key:
    print("❌ OPENAI_API_KEY 环境变量未设置！")
    print("请先设置: export OPENAI_API_KEY='你的key'")
    exit(1)

url = f"{base_url.rstrip('/')}/models"
req = urllib.request.Request(url)
req.add_header("Authorization", f"Bearer {api_key}")

print(f"📍 API Base URL: {base_url}")
print()

try:
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read())
except urllib.error.HTTPError as e:
    print(f"❌ HTTP {e.code}: {e.reason}")
    try:
        print(e.read().decode())
    except Exception:
        pass
    exit(1)
except Exception as e:
    print(f"❌ 请求失败: {e}")
    exit(1)

models = data.get("data", data if isinstance(data, list) else [])

if isinstance(models, list) and len(models) > 0:
    first = models[0]
    if isinstance(first, dict) and "id" in first:
        model_ids = sorted([m["id"] for m in models])
        owners = {m["id"]: m.get("owned_by", "?") for m in models if isinstance(m, dict)}
    else:
        model_ids = sorted([str(m) for m in models])
        owners = {}
else:
    print("(empty response)")
    print(json.dumps(data, indent=2)[:2000])
    exit(0)

print(f"📊 可用模型数: {len(model_ids)}")
print()

# Categorize
gpt = [m for m in model_ids if "gpt" in m.lower()]
o_series = [m for m in model_ids if (m.startswith("o") or m.startswith("o-")) and "gpt" not in m.lower()]
embedding = [m for m in model_ids if "embed" in m.lower() or "ada" in m.lower()]
other = [m for m in model_ids if m not in gpt and m not in o_series and m not in embedding]

print("=== GPT 系列（代码生成推荐）===")
for m in gpt:
    owner = owners.get(m, "")
    print(f"  • {m}  ({owner})" if owner else f"  • {m}")

print()
print("=== O 系列（推理模型）===")
for m in o_series:
    owner = owners.get(m, "")
    print(f"  • {m}  ({owner})" if owner else f"  • {m}")

print()
print("=== Embedding 模型 ===")
for m in embedding:
    owner = owners.get(m, "")
    print(f"  • {m}  ({owner})" if owner else f"  • {m}")

print()
print("=== 其他 ===")
for m in other:
    owner = owners.get(m, "")
    print(f"  • {m}  ({owner})" if owner else f"  • {m}")
