import json
import logging
import time
import uuid
import urllib.request
import urllib.parse
import websocket  # pip install websocket-client
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logging.basicConfig(level=logging.DEBUG, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

app = FastAPI()
COMFYUI_SERVER_ADDRESS = "192.168.1.151:8188"
CLIENT_ID = str(uuid.uuid4())

class AssetRequest(BaseModel):
    prompt: str

def queue_prompt(prompt_workflow):
    """POST the workflow to ComfyUI and return the queue response."""
    url = f"http://{COMFYUI_SERVER_ADDRESS}/prompt"
    p = {"prompt": prompt_workflow, "client_id": CLIENT_ID}
    data = json.dumps(p).encode('utf-8')
    log.debug("queue_prompt: POST %s (%d bytes)", url, len(data))

    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        resp = urllib.request.urlopen(req, timeout=30)
        body = resp.read().decode('utf-8')
        log.debug("queue_prompt: HTTP %s, body=%s", resp.status, body)
        result = json.loads(body)
        log.info("queue_prompt: prompt_id=%s", result.get("prompt_id"))
        return result
    except urllib.error.HTTPError as e:
        body = e.read().decode('utf-8')
        log.error("queue_prompt: HTTP %s, body=%s", e.code, body)
        raise

def get_history(prompt_id):
    """Fetch the history for a prompt_id and return the history dict."""
    url = f"http://{COMFYUI_SERVER_ADDRESS}/history/{prompt_id}"
    log.debug("get_history: GET %s", url)
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.loads(response.read().decode('utf-8'))

def extract_image_from_history(history):
    """Find the first image filename in a history response."""
    prompt_id = None
    if len(history) == 1:
        prompt_id = list(history.keys())[0]
    if prompt_id is None:
        log.error("extract_image: history has no/ambiguous entries")
        return None

    node_outputs = history[prompt_id]['outputs']
    for node_id in node_outputs:
        if 'images' in node_outputs[node_id]:
            filename = node_outputs[node_id]['images'][0]['filename']
            log.info("extract_image: found filename=%s", filename)
            return filename

    # Check if there was an error in the node outputs
    info = history[prompt_id].get('status', {})
    if info.get('status_str') != 'success':
        log.error("extract_image: prompt status=%s, messages=%s",
                   info.get('status_str'), info.get('messages'))
    return None

def wait_for_image(ws, prompt_id):
    """Listen on the WebSocket until the prompt finishes, then fetch history for the filename.

    Strategy:
    1. Poll WebSocket messages with a timeout.
    2. On 'executing' with node=None → done, fetch history.
    3. On 'status' with queue_remaining=0 → execution may have finished, check history.
    4. If nothing useful arrives for a while, fall back to polling history directly.
    """
    log.info("wait_for_image: starting to listen for prompt_id=%s", prompt_id)

    # Set a recv timeout so we can periodically check history as a fallback
    ws.settimeout(5.0)
    last_status = None
    start_time = time.monotonic()
    timeout = 300  # 5-minute hard cap

    while True:
        elapsed = time.monotonic() - start_time
        if elapsed > timeout:
            raise RuntimeError(f"wait_for_image: timed out after {elapsed:.0f}s")

        try:
            out = ws.recv()
        except websocket.WebSocketTimeoutException:
            # No WebSocket activity — check history to see if it already finished
            log.debug("wait_for_image: ws recv timeout, checking history as fallback")
            try:
                history = get_history(prompt_id)
                if prompt_id in history:
                    log.info("wait_for_image: prompt found in history after timeout")
                    return extract_image_from_history(history)
            except Exception:
                log.debug("wait_for_image: prompt not yet in history")
            continue
        except Exception:
            log.debug("wait_for_image: ws recv error, checking history")
            try:
                history = get_history(prompt_id)
                if prompt_id in history:
                    return extract_image_from_history(history)
            except Exception:
                pass
            continue

        if isinstance(out, str):
            message = json.loads(out)
            msg_type = message.get('type', '<no type>')
            log.debug("wait_for_image: ws message type=%s, data=%s", msg_type, message.get('data'))

            if msg_type == 'status':
                status_info = message.get('data', {}).get('status', {})
                queue_remaining = status_info.get('exec_info', {}).get('queue_remaining', -1)
                log.info("wait_for_image: queue_remaining=%s", queue_remaining)
                if queue_remaining == 0:
                    # Queue is empty — give it a moment, then check history
                    time.sleep(1)
                    try:
                        history = get_history(prompt_id)
                        if prompt_id in history:
                            log.info("wait_for_image: prompt in history after queue drained")
                            return extract_image_from_history(history)
                    except Exception:
                        log.debug("wait_for_image: prompt not yet in history")
                last_status = queue_remaining

            elif msg_type == 'executing':
                data = message['data']
                if data['node'] is None and data['prompt_id'] == prompt_id:
                    log.info("wait_for_image: execution finished for prompt_id=%s", prompt_id)
                    break
            elif msg_type == 'execution_error':
                log.error("wait_for_image: execution_error: %s", message.get('data'))
                raise RuntimeError(f"ComfyUI execution error: {message.get('data')}")
            elif msg_type == 'executed':
                log.debug("wait_for_image: node executed: %s", message.get('data', {}).get('node'))
        else:
            log.debug("wait_for_image: received binary/bytes frame (%d bytes)", len(out))

    # Fetch history to find the filenames
    history = get_history(prompt_id)
    log.debug("wait_for_image: history=%s", json.dumps(history))
    return extract_image_from_history(history)

@app.post("/generate-asset")
async def generate_asset(request: AssetRequest):
    ws = None
    try:
        log.info("generate_asset: received request: prompt=%r", request.prompt)

        # Load your saved API workflow
        log.debug("generate_asset: loading workflow_api.json")
        with open("workflow_api.json", "r") as f:
            workflow = json.load(f)
        log.debug("generate_asset: workflow nodes=%s", list(workflow.keys()))

        # Dynamically inject the agent's prompt into your positive prompt node
        # (Replace "6" with the actual node ID of your Positive CLIP Text Encode node)
        workflow["6"]["inputs"]["text"] = f"pixel art, {request.prompt}, retro game sprite, isolated background"
        log.info("generate_asset: set node 6 text = %r", workflow["6"]["inputs"]["text"])

        # Connect to ComfyUI WebSockets
        ws_url = f"ws://{COMFYUI_SERVER_ADDRESS}/ws?client_id={CLIENT_ID}"
        log.info("generate_asset: connecting WebSocket to %s", ws_url)
        ws = websocket.WebSocket()
        ws.connect(ws_url)
        log.info("generate_asset: WebSocket connected")

        # Queue the job and wait for the image filename
        prompt_info = queue_prompt(workflow)
        prompt_id = prompt_info['prompt_id']
        filename = wait_for_image(ws, prompt_id)

        if filename:
            image_url = f"http://{COMFYUI_SERVER_ADDRESS}/view?filename={filename}&type=output"
            log.info("generate_asset: success, image_url=%s", image_url)
            return {"status": "success", "image_url": image_url}
        raise HTTPException(status_code=500, detail="Failed to retrieve generated image.")

    except HTTPException:
        # Re-raise our own HTTP exceptions unchanged
        raise
    except Exception as e:
        log.exception("generate_asset: unhandled error")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if ws:
            try:
                ws.close()
                log.debug("generate_asset: WebSocket closed")
            except Exception:
                pass

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

