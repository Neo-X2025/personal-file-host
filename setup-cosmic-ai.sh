#!/bin/bash
set -e

# Define the absolute path of the current installation directory
INSTALL_DIR=$(pwd)

echo ">>> Creating cosmic.json..."
cat << 'EOF' > "$INSTALL_DIR/cosmic.json"
{
    "server_bin": "bin/llama-server",
    "models_dir": "models",
    "ui_dir": "ui",
    "host": "0.0.0.0",
    "port": 8080,
    "global_server_args": "--jinja --image-min-tokens 2048 --tools all -ngl 99",
    "inference_defaults": {
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5
    },
    "tiers": {
        "lite": {
            "max_loaded": 2,
            "models": {
                "dust": ["-m $dust", "--mmproj $mmproj-dust"],
                "meteor": ["-m $meteor", "--mmproj $mmproj-meteor"]
            }
        },
        "medium": {
            "max_loaded": 1,
            "models": {
                "comet": ["-m $comet", "--mmproj $mmproj-comet"],
                "moon": ["-m $moon", "--mmproj $mmproj-moon"]
            }
        },
        "heavy": {
            "max_loaded": 1,
            "models": {
                "nova": ["-m $nova", "--mmproj $mmproj-nova"],
                "quasar": ["-m $quasar", "--mmproj $mmproj-quasar"]
            }
        }
    }
}
EOF

echo ">>> Creating server.py..."
cat << 'EOF' > "$INSTALL_DIR/server.py"
#!/usr/bin/env python3
import os
import sys
import time
import json
import shlex
import re
import socket
import asyncio
import logging
import argparse
import subprocess
import copy
import httpx
import httpcore
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, HTTPException, Response
from fastapi.responses import JSONResponse, StreamingResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# ============================================================================
# PRODUCTION LOGGING SETUP
# ============================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("LlamaGateway")
logging.getLogger("httpx").setLevel(logging.WARNING)

# ============================================================================
# SYSTEM STATE & CONFIGURATION REGISTRY
# ============================================================================
class GatewayState:
    def __init__(self):
        self.config = {}
        self.models_dir = ""
        self.ui_dir = ""
        self.server_bin = ""
        self.base_host = "0.0.0.0"
        self.base_port = 8080
        
        # Parsed configurations
        self.global_args = []
        self.inference_defaults = {}
        self.used_ports = set()
        
        # Architecture State
        self.models_to_tier = {}  
        self.tier_configs = {}    
        self.model_metadata = {}  
        
        # Runtime State
        self.runtime_tiers = {}   

class TierRuntime:
    def __init__(self, max_loaded: int):
        self.max_loaded = max_loaded
        self.loaded_models = {}  
        self.condition = asyncio.Condition()

state = GatewayState()

DEFAULT_PARAMS = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 1.5
}

# ============================================================================
# HELPER: CLI PARSING & CONFIG INITIALIZATION
# ============================================================================

def generate_example_config(file_path: str):
    example = {
        "server_bin": "~/llama.cpp/build/bin/llama-server",
        "models_dir": "~/llama.cpp/models",
        "ui_dir": "~/llama.cpp/build/tools/ui/dist",
        "host": "0.0.0.0",
        "port": 8080,
        "global_server_args": "--jinja --image-min-tokens 2048 --tools all",
        "inference_defaults": DEFAULT_PARAMS,
        "tiers": {
            "fast_tier": {
                "max_loaded": 2,
                "models": {
                    "model-a": ["-m $model-a", "--mmproj $mmproj-a"],
                    "model-b": ["-m $model-b"]
                }
            },
            "heavy_tier": {
                "max_loaded": 1,
                "models": {
                    "model-c": ["-m $model-c", "--mmproj $mmproj-c"],
                    "model-d": ["-m $model-d"]
                }
            }
        }
    }
    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(example, f, indent=4)
    logger.info(f"Example configuration successfully generated at: {file_path}")

def resolve_model_args(args_list: list, models_dir: str) -> list:
    resolved = []
    clean_dir = models_dir.rstrip('/')
    
    def path_replacer(match):
        return os.path.join(clean_dir, match.group(1))
        
    for arg_str in args_list:
        expanded_str = re.sub(r'\$([\w\-\.]+)', path_replacer, arg_str)
        resolved.extend(shlex.split(expanded_str))
        
    return resolved

def find_available_port(start_port: int = 8081) -> int:
    port = start_port
    while True:
        if port not in state.used_ports:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(0.1)
                if s.connect_ex(('127.0.0.1', port)) != 0:
                    state.used_ports.add(port)
                    return port
        port += 1

# ============================================================================
# ASYNC SUBPROCESS ENGINE
# ============================================================================

async def start_process(model_name: str, tier_name: str) -> tuple[int, subprocess.Popen]:
    port = find_available_port()
    resolved_args = state.model_metadata[model_name]["args"]
    cmd = [state.server_bin, "--port", str(port), "--host", "127.0.0.1"] + state.global_args + resolved_args
    
    logger.info(f"Starting model '{model_name}' (Tier: {tier_name}) on port {port}.")
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    
    async with httpx.AsyncClient() as client:
        # Loop indefinitely until the model responds 200 OK or the process physically dies
        while True:
            if proc.poll() is not None:
                logger.error(f"Process crashed during initialization for model '{model_name}'.")
                raise RuntimeError(f"Engine failure for {model_name}")
            try:
                if (await client.get(f"http://127.0.0.1:{port}/health", timeout=1.0)).status_code == 200:
                    return port, proc
            except:
                pass
            await asyncio.sleep(1.0)

async def unload_model_process(tier_name: str, model_name: str):
    tier_rt = state.runtime_tiers[tier_name]
    m_data = tier_rt.loaded_models.pop(model_name)
    
    logger.info(f"Unloading model '{model_name}' to free resources for tier '{tier_name}'.")
    m_data["process"].terminate()
    try:
        m_data["process"].wait(timeout=5)
    except subprocess.TimeoutExpired:
        m_data["process"].kill()
        
    state.used_ports.discard(m_data["port"])
    await asyncio.sleep(1.0)

# ============================================================================
# FASTAPI LIFECYCLE & ROUTING
# ============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    state.used_ports.add(state.base_port)
    
    try:
        for tier_name, config in state.tier_configs.items():
            max_loaded = config["max_loaded"]
            tier_models = list(config["models"].keys())
            
            state.runtime_tiers[tier_name] = TierRuntime(max_loaded)
            
            models_to_load = tier_models[:max_loaded]
            for m in models_to_load:
                port, proc = await start_process(m, tier_name)
                state.runtime_tiers[tier_name].loaded_models[m] = {
                    "port": port, "process": proc, "active_requests": 0
                }
                
        logger.info(f"All initial models loaded. Gateway UI is live at http://{state.base_host}:{state.base_port}")
        yield
        
    finally:
        logger.warning("Initiating graceful shutdown. Terminating active processes.")
        for rt in state.runtime_tiers.values():
            for m_data in rt.loaded_models.values():
                if m_data["process"]: m_data["process"].terminate()

app = FastAPI(title="Llama Gateway", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])

@app.get("/v1/models")
async def get_models():
    data = []
    
    def generate_schema(model_id: str, real_schema: dict = None):
        has_vision = state.model_metadata[model_id]["has_vision"]
        mods = ["text", "image"] if has_vision else ["text"]
        
        base = {
            "id": model_id, "object": "model", "owned_by": "gateway",
            "status": {"value": "loaded"}, 
            "architecture": {"input_modalities": mods, "output_modalities": ["text"]}
        }
        
        if real_schema and "meta" in real_schema: 
            base["meta"] = real_schema["meta"]
        else: 
            base["meta"] = {"n_ctx": 8192, "n_vocab": 150000}
            
        return base

    async with httpx.AsyncClient() as client:
        for tier_name, config in state.tier_configs.items():
            tier_rt = state.runtime_tiers[tier_name]
            for m in config["models"].keys():
                real_schema = None
                if m in tier_rt.loaded_models:
                    port = tier_rt.loaded_models[m]["port"]
                    try:
                        resp = await client.get(f"http://127.0.0.1:{port}/v1/models", timeout=1.5)
                        if resp.status_code == 200: real_schema = resp.json()["data"][0]
                    except: pass
                data.append(generate_schema(m, real_schema))

    return {"object": "list", "data": data}

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    try: body = await request.json()
    except: body = {}
    
    model_name = body.get("model")
    if not model_name or model_name not in state.models_to_tier:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' missing or unconfigured.")
        
    tier_name = state.models_to_tier[model_name]
    tier_rt = state.runtime_tiers[tier_name]
    current_path = request.url.path
    
    async with tier_rt.condition:
        if model_name in tier_rt.loaded_models:
            tier_rt.loaded_models[model_name]["active_requests"] += 1
        else:
            while len(tier_rt.loaded_models) >= tier_rt.max_loaded:
                idle_model = next((m for m, data in tier_rt.loaded_models.items() if data["active_requests"] == 0), None)
                if idle_model:
                    await unload_model_process(tier_name, idle_model)
                    break 
                else:
                    logger.info(f"Queued request for '{model_name}'. Waiting for tier '{tier_name}' to become available.")
                    await tier_rt.condition.wait()
            
            port, proc = await start_process(model_name, tier_name)
            tier_rt.loaded_models[model_name] = {"port": port, "process": proc, "active_requests": 1}

    active_port = tier_rt.loaded_models[model_name]["port"]
    url = f"http://127.0.0.1:{active_port}{current_path}"
    
    try: return await proxy_request(body, url, tier_rt, model_name)
    except Exception as e:
        async with tier_rt.condition:
            tier_rt.loaded_models[model_name]["active_requests"] -= 1
            tier_rt.condition.notify_all()
        raise HTTPException(status_code=502, detail=f"Inference Fault: {str(e)}")

async def proxy_request(body: dict, url: str, tier_rt: TierRuntime, model_name: str):
    for k, v in state.inference_defaults.items():
        if k not in body: body[k] = v
            
    client = httpx.AsyncClient(timeout=None)
    req = client.build_request("POST", url, json=body)
    resp = await client.send(req, stream=True)
    
    async def stream_gen():
        try:
            async for chunk in resp.aiter_bytes(): yield chunk
        except (httpx.ReadError, httpcore.ReadError): pass
        finally:
            await resp.aclose()
            await client.aclose()
            async with tier_rt.condition:
                tier_rt.loaded_models[model_name]["active_requests"] -= 1
                tier_rt.condition.notify_all()
                        
    headers = {k: v for k, v in resp.headers.items() if k.lower() not in ("content-length", "transfer-encoding", "content-encoding")}
    return StreamingResponse(stream_gen(), status_code=resp.status_code, headers=headers)

@app.get("/props")
async def get_props_proxy():
    port = next((list(rt.loaded_models.values())[0]["port"] for rt in state.runtime_tiers.values() if rt.loaded_models), None)
    if port:
        async with httpx.AsyncClient() as client:
            try:
                resp = await client.get(f"http://127.0.0.1:{port}/props", timeout=2.0)
                if resp.status_code == 200:
                    data = resp.json()
                    data["role"] = "router"
                    data["max_instances"] = 4
                    data["models_autoload"] = True
                    return data
            except: pass

    return {
        "role": "router", "max_instances": 4, "models_autoload": True, 
        "model_alias": "llama-server", "model_path": "none",
        "default_generation_settings": {"params": None, "n_ctx": 0},
        "ui_settings": {}, "webui_settings": {}, "build_info": "cosmic-gateway"
    }

@app.api_route("/cors-proxy", methods=["GET", "POST", "OPTIONS", "HEAD", "PUT", "DELETE"])
async def proxy_cors_endpoint(request: Request):
    port = next((list(rt.loaded_models.values())[0]["port"] for rt in state.runtime_tiers.values() if rt.loaded_models), None)
    if not port: return Response(status_code=503)
        
    url = f"http://127.0.0.1:{port}/cors-proxy"
    if request.url.query:
        url += f"?{request.url.query}"
        
    client = httpx.AsyncClient(timeout=None)
    req = client.build_request(request.method, url, headers=request.headers, content=await request.body())
    resp = await client.send(req, stream=True)
    
    async def stream_gen():
        try:
            async for chunk in resp.aiter_bytes(): yield chunk
        except (httpx.ReadError, httpcore.ReadError): pass
        finally:
            await resp.aclose()
            await client.aclose()
            
    headers = {k: v for k, v in resp.headers.items() if k.lower() not in ("content-length", "transfer-encoding", "content-encoding")}
    return StreamingResponse(stream_gen(), status_code=resp.status_code, headers=headers)

@app.get("/tools")
async def proxy_tools():
    port = state.base_port + 1 
    async with httpx.AsyncClient() as client:
        try: return Response(content=(await client.get(f"http://127.0.0.1:{port}/tools", timeout=2.0)).content, status_code=200)
        except: return Response(content="[]", status_code=200)

@app.api_route("/{path:path}", methods=["GET", "HEAD"])
async def server_interface_assets(path: str):
    local_file = os.path.join(state.ui_dir, path if path else "index.html")
    if os.path.isfile(local_file): return FileResponse(local_file)
    raise HTTPException(status_code=404, detail="UI Asset not found.")

# ============================================================================
# MAIN APPLICATION ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Llama Gateway: A dynamic, queue-locking routing engine for llama.cpp.",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("-s", "--llama-server-bin", type=str, help="Absolute path to llama-server binary. Overrides config.")
    parser.add_argument("-m", "--models-dir", type=str, help="Base directory containing models and mmproj files. Overrides config.")
    parser.add_argument("-u", "--llama-ui-dir", type=str, help="Directory containing SvelteKit index.html. Overrides config.")
    parser.add_argument("-c", "--config", type=str, help="Path to JSON configuration file (Overrides defaults).")
    parser.add_argument("-H", "--host", type=str, help="Gateway bind IP. Overrides config file.")
    parser.add_argument("-p", "--port", type=int, help="Gateway primary port. Overrides config file.")
    parser.add_argument("--init-config", type=str, help="Generates an example JSON configuration at the specified path and exits.")
    
    args = parser.parse_args()

    if args.init_config:
        generate_example_config(args.init_config)
        sys.exit(0)

    if not args.config or not os.path.exists(args.config):
        logger.error(f"Configuration file missing or not found: {args.config}")
        sys.exit(1)

    with open(args.config, 'r', encoding='utf-8') as f:
        config_data = json.load(f)

    # Hydrate Paths with Tilde Expansion
    state.server_bin = os.path.expanduser(args.llama_server_bin if args.llama_server_bin else config_data.get("server_bin", "llama-server"))
    state.models_dir = os.path.expanduser(args.models_dir if args.models_dir else config_data.get("models_dir", "./models"))
    state.ui_dir = os.path.expanduser(args.llama_ui_dir if args.llama_ui_dir else config_data.get("ui_dir", "./ui"))
    state.base_host = args.host if args.host else config_data.get("host", "0.0.0.0")
    state.base_port = args.port if args.port else config_data.get("port", 8080)
    
    # Validation occurs after parsing
    if not os.path.isfile(state.server_bin) or not os.access(state.server_bin, os.X_OK):
        logger.error(f"Cannot execute llama-server binary at {state.server_bin}")
        sys.exit(1)
        
    state.global_args = shlex.split(config_data.get("global_server_args", ""))
    state.inference_defaults = config_data.get("inference_defaults", DEFAULT_PARAMS)
    
    raw_tiers = config_data.get("tiers", {})
    initial_load_count = 0
    
    for tier_name, t_config in raw_tiers.items():
        models_dict = t_config.get("models", {})
        total_models = len(models_dict)
        
        if total_models == 0: continue
            
        raw_max = t_config.get("max_loaded", 1)
        safe_max = max(1, min(raw_max, total_models))
        initial_load_count += safe_max
        
        state.tier_configs[tier_name] = {"max_loaded": safe_max, "models": models_dict}
        
        for model_name, arg_list in models_dict.items():
            state.models_to_tier[model_name] = tier_name
            resolved = resolve_model_args(arg_list, state.models_dir)
            has_vision = any("--mmproj" in a for a in resolved)
            state.model_metadata[model_name] = {"has_vision": has_vision, "args": resolved}

    total_tiers = len(state.tier_configs)
    total_models_configured = len(state.models_to_tier)
    
    logger.info(f"Initialized configuration: {total_models_configured} models across {total_tiers} tiers. Preparing to load {initial_load_count} models.")
    
    uvicorn.run(app, host=state.base_host, port=state.base_port, log_level="warning")
EOF

chmod +x "$INSTALL_DIR/server.py"
echo ">>> Permissions applied to server.py."

echo ">>> Creating directories..."
mkdir -p "$INSTALL_DIR/bin"
mkdir -p "$INSTALL_DIR/ui"
mkdir -p "$INSTALL_DIR/models"

echo ">>> Starting parallel downloads of all assets..."
pids=()

wget -qO "llama-server.zip" "https://raw.githubusercontent.com/Neo-X2025/personal-file-host/refs/heads/main/llama-server.zip" & pids+=($!)
wget -qO "ui.zip" "https://raw.githubusercontent.com/Neo-X2025/personal-file-host/refs/heads/main/ui.zip" & pids+=($!)

wget -qO "$INSTALL_DIR/models/dust" "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/Qwen3.5-0.8B-BF16.gguf" & pids+=($!)
wget -qO "$INSTALL_DIR/models/mmproj-dust" "https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF/resolve/main/mmproj-F32.gguf" & pids+=($!)
wget -qO "$INSTALL_DIR/models/meteor" "https://huggingface.co/HauhauCS/Qwen3.5-2B-Uncensored-HauhauCS-Aggressive/resolve/main/Qwen3.5-2B-Uncensored-HauhauCS-Aggressive-BF16.gguf" & pids+=($!)
wget -qO "$INSTALL_DIR/models/mmproj-meteor" "https://huggingface.co/HauhauCS/Qwen3.5-2B-Uncensored-HauhauCS-Aggressive/resolve/main/mmproj-Qwen3.5-2B-Uncensored-HauhauCS-Aggressive-f16.gguf" & pids+=($!)
wget -qO "$INSTALL_DIR/models/comet" "https://huggingface.co/HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive/resolve/main/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-BF16.gguf" & pids+=($!)
wget -qO "$INSTALL_DIR/models/mmproj-comet" "https://huggingface.co/HauhauCS/Qwen3.5-4B-Uncensored-HauhauCS-Aggressive/resolve/main/mmproj-Qwen3.5-4B-Uncensored-HauhauCS-Aggressive-BF16.gguf" & pids+=($!)
wget -qO "$INSTALL_DIR/models/moon" "https://huggingface.co/HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive/resolve/main/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-BF16.gguf" & pids+=($!)
wget -qO "$INSTALL_DIR/models/mmproj-moon" "https://huggingface.co/HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive/resolve/main/mmproj-Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-BF16.gguf" & pids+=($!)
wget -qO "$INSTALL_DIR/models/nova" "https://huggingface.co/HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive/resolve/main/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q8_K_P.gguf" & pids+=($!)
wget -qO "$INSTALL_DIR/models/mmproj-nova" "https://huggingface.co/HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive/resolve/main/mmproj-Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-f16.gguf" & pids+=($!)
wget -qO "$INSTALL_DIR/models/quasar" "https://huggingface.co/HauhauCS/Qwen3.6-27B-Uncensored-HauhauCS-Balanced/resolve/main/Qwen3.6-27B-Uncensored-HauhauCS-Balanced-Q8_K_P.gguf" & pids+=($!)
wget -qO "$INSTALL_DIR/models/mmproj-quasar" "https://huggingface.co/HauhauCS/Qwen3.6-27B-Uncensored-HauhauCS-Balanced/resolve/main/mmproj-Qwen3.6-27B-Uncensored-HauhauCS-Balanced-f16.gguf" & pids+=($!)

# Track files
files=(
    "llama-server.zip"
    "ui.zip"
    "models/dust"
    "models/mmproj-dust"
    "models/meteor"
    "models/mmproj-meteor"
    "models/comet"
    "models/mmproj-comet"
    "models/moon"
    "models/mmproj-moon"
    "models/nova"
    "models/mmproj-nova"
    "models/quasar"
    "models/mmproj-quasar"
)

echo "--- Live Download Progress ---"
# Reserve lines in the terminal
for file in "${files[@]}"; do echo ""; done

while true; do
    # Move cursor up by the number of files
    printf "\033[%dA" ${#files[@]}
    
    running=0
    for pid in "${pids[@]}"; do
        if kill -0 $pid 2>/dev/null; then ((running++)); fi
    done
    
    for file in "${files[@]}"; do
        if [ -f "$INSTALL_DIR/$file" ]; then
            # Grab current size
            size=$(du -h "$INSTALL_DIR/$file" 2>/dev/null | awk '{print $1}')
            # \033[K clears the line from cursor to end to prevent trailing artifacts
            printf "\033[K%-20s : %8s\n" "$(basename $file)" "$size"
        else
            printf "\033[K%-20s : %8s\n" "$(basename $file)" "0"
        fi
    done
    
    # Break when all wgets close
    if [ $running -eq 0 ]; then break; fi
    sleep 1
done

# Check exit codes. If any download failed, halt the script.
for pid in "${pids[@]}"; do
    wait $pid
done

echo ">>> All downloads have successfully completed."

echo ">>> Extracting files..."
unzip -q -o llama-server.zip -d "$INSTALL_DIR/bin"
rm llama-server.zip
unzip -q -o ui.zip -d "$INSTALL_DIR/ui"
rm ui.zip

echo ">>> Setting up systemd service..."
SERVICE_FILE="/etc/systemd/system/cosmic-ai.service"

sudo tee "$SERVICE_FILE" > /dev/null << EOF
[Unit]
Description=Cosmic AI Gateway Service
After=network.target

[Service]
Type=simple
User=$USER
WorkingDirectory=$INSTALL_DIR
Environment="LD_LIBRARY_PATH=$INSTALL_DIR/bin"
ExecStart=$INSTALL_DIR/server.py -c $INSTALL_DIR/cosmic.json
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

echo ">>> Reloading daemon and starting the cosmic-ai service..."
sudo systemctl daemon-reload
sudo systemctl enable cosmic-ai.service
sudo systemctl start cosmic-ai.service

echo ">>> Setup fully complete. Check status with: sudo systemctl status cosmic-ai.service"